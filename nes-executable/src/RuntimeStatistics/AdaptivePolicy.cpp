/*
    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        https://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
*/

#include <RuntimeStatistics/AdaptivePolicy.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorControl.hpp>
#include <fmt/format.h>

namespace NES
{

AdaptivePolicy::AdaptivePolicy(AdaptivePolicyConfiguration configuration) : configuration(std::move(configuration))
{
}

std::optional<AdaptiveDecision>
AdaptivePolicy::escalate(const std::chrono::steady_clock::time_point now, const InferenceOperatorSignals& signals) const
{
    const auto& active = signals.active;
    const auto larger = std::ranges::upper_bound(signals.candidateBatchSizes, active.batchSize);
    if (larger != signals.candidateBatchSizes.end() && signals.meanBatch.has_value()
        && *signals.meanBatch >= configuration.growFillRatio * static_cast<double>(active.batchSize))
    {
        return AdaptiveDecision{
            .queryId = signals.queryId,
            .operatorId = signals.operatorId,
            .from = active,
            .to = {.batchSize = *larger, .int8 = active.int8},
            .reason = fmt::format("overload, batches fill ({:.2f} of {})", *signals.meanBatch, active.batchSize)};
    }
    if (signals.hasInt8Variant && !active.int8)
    {
        const auto state = operators.find({signals.queryId.getRawValue(), signals.operatorId.getRawValue()});
        const bool hasBaseline = state != operators.end() && state->second.baseline.has_value();
        const bool blocked
            = state != operators.end() && state->second.int8BlockedUntil.has_value() && now < *state->second.int8BlockedUntil;
        if (hasBaseline && !blocked)
        {
            return AdaptiveDecision{
                .queryId = signals.queryId,
                .operatorId = signals.operatorId,
                .from = active,
                .to = {.batchSize = active.batchSize, .int8 = true},
                .reason = "overload, switch to int8"};
        }
    }
    return std::nullopt;
}

std::optional<AdaptiveDecision> AdaptivePolicy::relax(const InferenceOperatorSignals& signals) const
{
    const auto& active = signals.active;
    if (active.int8)
    {
        return AdaptiveDecision{
            .queryId = signals.queryId,
            .operatorId = signals.operatorId,
            .from = active,
            .to = {.batchSize = active.batchSize, .int8 = false},
            .reason = "underload, back to the declared model"};
    }
    if (signals.meanBatch.has_value() && *signals.meanBatch < configuration.shrinkFillRatio * static_cast<double>(active.batchSize))
    {
        /// The smallest batch size that still holds the mean batch.
        const auto fitting = std::ranges::lower_bound(
            signals.candidateBatchSizes, *signals.meanBatch, {}, [](const uint64_t size) { return static_cast<double>(size); });
        if (fitting != signals.candidateBatchSizes.end() && *fitting < active.batchSize)
        {
            return AdaptiveDecision{
                .queryId = signals.queryId,
                .operatorId = signals.operatorId,
                .from = active,
                .to = {.batchSize = *fitting, .int8 = false},
                .reason = fmt::format("underload, batches do not fill ({:.2f} of {})", *signals.meanBatch, active.batchSize)};
        }
    }
    return std::nullopt;
}

std::vector<AdaptiveDecision> AdaptivePolicy::evaluate(
    const std::chrono::steady_clock::time_point now,
    const WorkerSignals& worker,
    const std::vector<InferenceOperatorSignals>& operatorSignals)
{
    std::vector<AdaptiveDecision> decisions;
    if (std::ranges::any_of(operatorSignals, &InferenceOperatorSignals::switching))
    {
        return decisions;
    }

    /// Learn the baselines and apply the accuracy guard, independent of the load.
    for (const auto& signals : operatorSignals)
    {
        auto& state = operators[{signals.queryId.getRawValue(), signals.operatorId.getRawValue()}];
        if (!signals.meanConfidence.has_value())
        {
            continue;
        }
        if (!signals.active.int8)
        {
            state.baseline = state.baseline.has_value()
                ? ((1 - configuration.baselineSmoothing) * *state.baseline) + (configuration.baselineSmoothing * *signals.meanConfidence)
                : *signals.meanConfidence;
            continue;
        }
        const auto allowedDrop = signals.maxConfidenceDrop.value_or(configuration.defaultMaxConfidenceDrop);
        if (state.baseline.has_value() && *signals.meanConfidence < *state.baseline - allowedDrop)
        {
            state.int8BlockedUntil = now + configuration.int8BlockAfterGuard;
            decisions.push_back(
                {.queryId = signals.queryId,
                 .operatorId = signals.operatorId,
                 .from = signals.active,
                 .to = {.batchSize = signals.active.batchSize, .int8 = false},
                 .reason = fmt::format(
                     "accuracy guard, confidence {:.3f} below baseline {:.3f} - {:.3f}",
                     *signals.meanConfidence,
                     *state.baseline,
                     allowedDrop)});
        }
    }
    if (!decisions.empty())
    {
        lastSwitch = now;
        overloadStreak = 0;
        underloadStreak = 0;
        return decisions;
    }

    if (!worker.utilization.has_value())
    {
        return decisions;
    }
    const bool overloaded
        = *worker.utilization > configuration.overloadUtilization || worker.maxBlockedFraction > configuration.overloadBlockedFraction;
    const bool underloaded = *worker.utilization < configuration.underloadUtilization && worker.maxBlockedFraction == 0;
    overloadStreak = overloaded ? overloadStreak + 1 : 0;
    underloadStreak = underloaded ? underloadStreak + 1 : 0;
    if (lastSwitch.has_value() && now - *lastSwitch < configuration.cooldown)
    {
        return decisions;
    }

    /// The operator that occupies the most worker threads first.
    auto ranked = operatorSignals;
    std::ranges::sort(ranked, std::ranges::greater{}, &InferenceOperatorSignals::modelBusyCores);
    std::optional<AdaptiveDecision> decision;
    if (overloadStreak >= configuration.overloadEvaluations)
    {
        for (const auto& signals : ranked)
        {
            if ((decision = escalate(now, signals)))
            {
                break;
            }
        }
    }
    else if (underloadStreak >= configuration.underloadEvaluations)
    {
        for (const auto& signals : ranked | std::views::reverse)
        {
            if ((decision = relax(signals)))
            {
                break;
            }
        }
    }
    if (decision.has_value())
    {
        decision->reason += fmt::format(", utilization {:.2f}, blocked {:.2f}", *worker.utilization, worker.maxBlockedFraction);
        decisions.push_back(std::move(*decision));
        lastSwitch = now;
        overloadStreak = 0;
        underloadStreak = 0;
    }
    return decisions;
}

std::optional<double> AdaptivePolicy::getBaseline(const QueryId queryId, const OperatorId operatorId) const
{
    const auto state = operators.find({queryId.getRawValue(), operatorId.getRawValue()});
    return state != operators.end() ? state->second.baseline : std::nullopt;
}

void AdaptivePolicy::forgetQuery(const QueryId queryId)
{
    std::erase_if(operators, [queryId](const auto& entry) { return entry.first.first == queryId.getRawValue(); });
}

}
