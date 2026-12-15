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

#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorControl.hpp>

namespace NES
{

/// The thresholds of the adaptive policy. Each pair of thresholds is a fixed hysteresis: the policy escalates quickly on
/// overload and backs off only after a long underload.
struct AdaptivePolicyConfiguration
{
    /// The worker is overloaded above this utilization of its worker threads, or above `overloadBlockedFraction`.
    double overloadUtilization = 0.9;
    /// The fraction of time backpressure blocks a source that counts as overload.
    double overloadBlockedFraction = 0.05;
    /// The worker is underloaded below this utilization, without backpressure.
    double underloadUtilization = 0.6;
    /// How many consecutive evaluations must see overload, or underload, before the policy acts.
    uint32_t overloadEvaluations = 2;
    uint32_t underloadEvaluations = 20;
    /// No switch follows another within this time, so the statistics of a setting settle before the next decision.
    std::chrono::milliseconds cooldown{5000};
    /// A larger batch size only helps if the batches fill: grow it if the mean batch reaches this fraction of the
    /// batch size, and shrink it if the mean batch is below `shrinkFillRatio` of it.
    double growFillRatio = 0.75;
    double shrinkFillRatio = 0.5;
    /// The confidence drop allowed under int8 for a model that does not declare one.
    double defaultMaxConfidenceDrop = 0.05;
    /// How long int8 stays off after the accuracy guard switched back to the declared model.
    std::chrono::milliseconds int8BlockAfterGuard{30000};
    /// The weight of the newest mean confidence in the exponentially smoothed baseline of the declared model.
    double baselineSmoothing = 0.2;
};

/// An inference operator as the policy sees it in one evaluation.
struct InferenceOperatorSignals
{
    QueryId queryId = INVALID_QUERY_ID;
    OperatorId operatorId = INVALID<OperatorId>;
    InferenceSetting active;
    std::vector<uint64_t> candidateBatchSizes;
    bool hasInt8Variant = false;
    std::optional<double> maxConfidenceDrop;
    bool switching = false;
    /// Over a recent window of the current setting, none if it has too few model calls.
    std::optional<double> meanBatch;
    /// Over a recent window of the current setting, none if it has too few confidences.
    std::optional<double> meanConfidence;
    /// The worker threads the operator's model calls occupy, which ranks the operators under overload.
    double modelBusyCores = 0;
};

/// The worker as the policy sees it in one evaluation.
struct WorkerSignals
{
    /// None until the worker has a utilization window.
    std::optional<double> utilization;
    /// The largest fraction of time that backpressure blocked any source of the worker.
    double maxBlockedFraction = 0;
};

/// A setting the policy wants an operator to switch to, and why.
struct AdaptiveDecision
{
    QueryId queryId = INVALID_QUERY_ID;
    OperatorId operatorId = INVALID<OperatorId>;
    InferenceSetting from;
    InferenceSetting to;
    std::string reason;
};

/// Chooses the batch size and model of the inference operators of a worker with fixed thresholds and hysteresis.
///
/// Under sustained overload it takes, for the operator that occupies the most worker threads, the free lever first: a
/// larger batch size if its batches fill. Then the lever that costs accuracy: the int8 variant, if the accuracy guard
/// allows it. Under sustained underload it releases them in the opposite order: back to the declared model, then a
/// smaller batch size if the batches do not fill.
///
/// The accuracy guard: while an operator runs its declared model, the policy smooths the mean confidence into a
/// baseline. The int8 variant may run while its mean confidence stays within the model's maximum confidence drop of
/// that baseline; otherwise the policy switches back at once, whatever the load, and keeps int8 off for a while.
class AdaptivePolicy
{
public:
    explicit AdaptivePolicy(AdaptivePolicyConfiguration configuration);

    /// The switches to make at `now`. At most one switch for load, as the effect of a switch has to be measured before the
    /// next, plus the switches of the accuracy guard. Nothing while an operator is switching.
    [[nodiscard]] std::vector<AdaptiveDecision> evaluate(
        std::chrono::steady_clock::time_point now, const WorkerSignals& worker, const std::vector<InferenceOperatorSignals>& operators);

    /// The confidence baseline of the declared model of an operator, if the policy learned one.
    [[nodiscard]] std::optional<double> getBaseline(QueryId queryId, OperatorId operatorId) const;

    /// Forgets the operators of `queryId`.
    void forgetQuery(QueryId queryId);

private:
    struct OperatorState
    {
        std::optional<double> baseline;
        std::optional<std::chrono::steady_clock::time_point> int8BlockedUntil;
    };

    using Key = std::pair<QueryId::Underlying, OperatorId::Underlying>;

    [[nodiscard]] std::optional<AdaptiveDecision>
    escalate(std::chrono::steady_clock::time_point now, const InferenceOperatorSignals& signals) const;
    [[nodiscard]] std::optional<AdaptiveDecision> relax(const InferenceOperatorSignals& signals) const;

    AdaptivePolicyConfiguration configuration;
    std::map<Key, OperatorState> operators;
    uint32_t overloadStreak = 0;
    uint32_t underloadStreak = 0;
    std::optional<std::chrono::steady_clock::time_point> lastSwitch;
};

}
