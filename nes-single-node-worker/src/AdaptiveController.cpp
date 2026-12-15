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

#include <AdaptiveController.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/AdaptivePolicy.hpp>
#include <RuntimeStatistics/InferenceOperatorControl.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <Util/Logger/Logger.hpp>
#include <fmt/format.h>
#include <ErrorHandling.hpp>
#include <RuntimeStatisticsSampler.hpp>

namespace NES
{

namespace
{
int64_t epochMillis()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string optionalValue(const std::optional<double>& value)
{
    return value.has_value() ? fmt::format("{:.4f}", *value) : std::string{};
}
}

AdaptiveController::AdaptiveController(
    std::shared_ptr<RuntimeStatisticsRegistry> registry,
    std::shared_ptr<const RuntimeStatisticsSampler> sampler,
    AdaptiveControllerConfiguration configuration)
    : registry(std::move(registry))
    , sampler(std::move(sampler))
    , configuration(std::move(configuration))
    , policy(this->configuration.policy)
    , lastCycle(std::chrono::steady_clock::now())
{
    PRECONDITION(this->registry != nullptr && this->sampler != nullptr, "the controller needs the runtime statistics");
    if (!this->configuration.outputPrefix.empty())
    {
        auto path = this->configuration.outputPrefix;
        path += "_controller.csv";
        output.open(path, std::ios::out | std::ios::trunc);
        if (!output)
        {
            throw CannotOpenSink("Cannot open the adaptive controller output {}", path.string());
        }
        output << "time_ms,query,operator,from_batch_size,from_int8,to_batch_size,to_int8,accepted,utilization,max_blocked,"
                  "mean_batch,mean_confidence,baseline,reason\n";

        auto switchesPath = this->configuration.outputPrefix;
        switchesPath += "_switches.csv";
        switchOutput.open(switchesPath, std::ios::out | std::ios::trunc);
        if (!switchOutput)
        {
            throw CannotOpenSink("Cannot open the adaptive controller output {}", switchesPath.string());
        }
        switchOutput << "time_ms,query,operator,event,from_batch_size,from_int8,to_batch_size,to_int8,runtimes,duration_ms,"
                        "rss_before_bytes,rss_after_bytes\n";
    }
}

AdaptiveController::~AdaptiveController()
{
    if (thread.joinable())
    {
        thread.request_stop();
        thread.join();
    }
    /// The events of the last moments of the queries, e.g., runtimes freed when a query ended.
    try
    {
        const std::scoped_lock lock(mutex);
        drainSwitchLogs({});
    }
    catch (...)
    {
        tryLogCurrentException();
    }
}

void AdaptiveController::drainSwitchLogs(const std::set<QueryId>& runningQueries)
{
    for (auto entry = switchLogs.begin(); entry != switchLogs.end();)
    {
        const auto& [key, switchLog] = *entry;
        for (const auto& event : switchLog->take())
        {
            if (!switchOutput.is_open())
            {
                continue;
            }
            const auto kind = event.kind == InferenceSwitchEvent::Kind::Initial
                ? "initial"
                : (event.kind == InferenceSwitchEvent::Kind::Swapped ? "swapped" : "released");
            switchOutput << fmt::format(
                "{},{},{},{},{},{},{},{},{},{},{},{}\n",
                std::chrono::duration_cast<std::chrono::milliseconds>(event.time.time_since_epoch()).count(),
                key.first,
                key.second,
                kind,
                event.from.batchSize,
                event.from.int8 ? 1 : 0,
                event.to.batchSize,
                event.to.int8 ? 1 : 0,
                event.runtimes,
                event.duration.count(),
                event.residentBytesBefore,
                event.residentBytesAfter);
        }
        /// An ended query's operator may still free runtimes until its log is the controller's alone.
        if (!runningQueries.contains(QueryId(key.first)) && switchLog.use_count() == 1)
        {
            entry = switchLogs.erase(entry);
        }
        else
        {
            ++entry;
        }
    }
    switchOutput.flush();
}

void AdaptiveController::start()
{
    thread = std::jthread(
        [this](const std::stop_token& stopToken)
        {
            auto next = std::chrono::steady_clock::now();
            while (!stopToken.stop_requested())
            {
                next += configuration.interval;
                std::this_thread::sleep_until(next);
                try
                {
                    evaluate();
                }
                catch (...)
                {
                    tryLogCurrentException();
                }
            }
        });
}

void AdaptiveController::evaluate()
{
    const std::scoped_lock lock(mutex);
    const auto now = std::chrono::steady_clock::now();
    const auto registered = registry->collect();

    /// The queries that ended since the last evaluation.
    for (const auto queryId : knownQueries)
    {
        if (!registered.contains(queryId))
        {
            policy.forgetQuery(queryId);
        }
    }
    knownQueries.clear();

    std::vector<std::pair<std::shared_ptr<InferenceOperatorControl>, QueryId>> controls;
    WorkerSignals worker;
    for (const auto& [queryId, statistics] : registered)
    {
        knownQueries.insert(queryId);
        for (const auto& weakControl : statistics.inferenceControls)
        {
            if (auto control = weakControl.lock())
            {
                controls.emplace_back(std::move(control), queryId);
            }
        }
        if (statistics.backpressure != nullptr)
        {
            for (const auto& source : statistics.backpressure->blockedTimes())
            {
                if (const auto window = sampler->backpressureWindow(queryId, source.source, configuration.loadWindow);
                    window && window->seconds() > 0)
                {
                    worker.maxBlockedFraction
                        = std::max(worker.maxBlockedFraction, static_cast<double>(window->delta.blockedNanos) / 1e9 / window->seconds());
                }
            }
        }
    }
    if (const auto window = sampler->workerWindow(configuration.loadWindow); window && window->seconds() > 0 && window->delta.threads > 0)
    {
        worker.utilization
            = static_cast<double>(window->delta.busyNanos) / 1e9 / (window->seconds() * static_cast<double>(window->delta.threads));
    }

    for (const auto& [control, queryId] : controls)
    {
        switchLogs.try_emplace({queryId.getRawValue(), control->getOperatorId().getRawValue()}, control->getSwitchLog());
    }
    drainSwitchLogs(knownQueries);

    if (configuration.cycle.count() > 0)
    {
        cycle(now, controls);
        return;
    }

    std::vector<InferenceOperatorSignals> operators;
    operators.reserve(controls.size());
    for (const auto& [control, queryId] : controls)
    {
        InferenceOperatorSignals signals{
            .queryId = queryId,
            .operatorId = control->getOperatorId(),
            .active = control->getActiveSetting(),
            .candidateBatchSizes = control->getCandidateBatchSizes(),
            .hasInt8Variant = control->hasInt8Variant(),
            .maxConfidenceDrop = control->getMaxConfidenceDrop(),
            .switching = control->isSwitching(),
            .meanBatch = std::nullopt,
            .meanConfidence = std::nullopt,
            .modelBusyCores = 0};
        if (const auto window = sampler->inferenceWindowOfCurrentSetting(queryId, signals.operatorId, configuration.operatorWindow))
        {
            const auto& delta = window->delta;
            if (window->sufficient && delta.calls > 0)
            {
                signals.meanBatch = static_cast<double>(delta.records) / static_cast<double>(delta.calls);
            }
            if (delta.confidences >= configuration.minimumConfidences)
            {
                signals.meanConfidence = delta.meanConfidence();
            }
            if (window->seconds() > 0)
            {
                signals.modelBusyCores = static_cast<double>(delta.modelNanos) / 1e9 / window->seconds();
            }
        }
        operators.push_back(std::move(signals));
    }

    for (const auto& decision : policy.evaluate(now, worker, operators))
    {
        const auto control = std::ranges::find_if(
            controls,
            [&decision](const auto& entry)
            { return entry.second == decision.queryId && entry.first->getOperatorId() == decision.operatorId; });
        const bool accepted = control != controls.end() && control->first->requestSetting(decision.to);
        const auto signals = std::ranges::find_if(
            operators,
            [&decision](const auto& entry) { return entry.queryId == decision.queryId && entry.operatorId == decision.operatorId; });
        log(decision, accepted, worker, signals != operators.end() ? &*signals : nullptr);
    }
}

void AdaptiveController::cycle(
    const std::chrono::steady_clock::time_point now,
    const std::vector<std::pair<std::shared_ptr<InferenceOperatorControl>, QueryId>>& controls)
{
    if (now - lastCycle < configuration.cycle)
    {
        return;
    }
    lastCycle = now;
    for (const auto& [control, queryId] : controls)
    {
        std::vector<InferenceSetting> settings;
        for (const auto batchSize : control->getCandidateBatchSizes())
        {
            settings.push_back({.batchSize = batchSize, .int8 = false});
            if (configuration.cycleInt8 && control->hasInt8Variant())
            {
                settings.push_back({.batchSize = batchSize, .int8 = true});
            }
        }
        if (settings.size() < 2 || control->isSwitching())
        {
            continue;
        }
        auto& position = cyclePositions[{queryId.getRawValue(), control->getOperatorId().getRawValue()}];
        position = (position + 1) % settings.size();
        const AdaptiveDecision decision{
            .queryId = queryId,
            .operatorId = control->getOperatorId(),
            .from = control->getActiveSetting(),
            .to = settings.at(position),
            .reason = "cycle"};
        log(decision, control->requestSetting(decision.to), {}, nullptr);
    }
}

void AdaptiveController::log(
    const AdaptiveDecision& decision, const bool accepted, const WorkerSignals& worker, const InferenceOperatorSignals* signals)
{
    NES_INFO(
        "Adaptive controller: operator {} of query {} from batch size {}{} to {}{} ({}){}",
        decision.operatorId,
        decision.queryId,
        decision.from.batchSize,
        decision.from.int8 ? " int8" : "",
        decision.to.batchSize,
        decision.to.int8 ? " int8" : "",
        decision.reason,
        accepted ? "" : ", rejected by the operator");
    if (!output.is_open())
    {
        return;
    }
    auto reason = decision.reason;
    std::ranges::replace(reason, ',', ';');
    output << fmt::format(
        "{},{},{},{},{},{},{},{},{},{:.4f},{},{},{},{}\n",
        epochMillis(),
        decision.queryId,
        decision.operatorId,
        decision.from.batchSize,
        decision.from.int8 ? 1 : 0,
        decision.to.batchSize,
        decision.to.int8 ? 1 : 0,
        accepted ? 1 : 0,
        optionalValue(worker.utilization),
        worker.maxBlockedFraction,
        signals != nullptr ? optionalValue(signals->meanBatch) : std::string{},
        signals != nullptr ? optionalValue(signals->meanConfidence) : std::string{},
        optionalValue(policy.getBaseline(decision.queryId, decision.operatorId)),
        reason);
    output.flush();
}

}
