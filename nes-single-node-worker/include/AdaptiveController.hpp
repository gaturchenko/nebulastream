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
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/AdaptivePolicy.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <RuntimeStatisticsSampler.hpp>

namespace NES
{

struct AdaptiveControllerConfiguration
{
    std::chrono::milliseconds interval{500};
    AdaptivePolicyConfiguration policy;
    /// The windows of the operator statistics the policy reads: the mean batch and the mean confidence of the current
    /// setting. Their minimum events count model calls.
    WindowPolicy operatorWindow{
        .minimumEvents = 16, .minimumSpan = std::chrono::milliseconds{1000}, .maximumSpan = std::chrono::milliseconds{30000}};
    /// The windows of the worker's utilization and of backpressure, bounded only in time.
    WindowPolicy loadWindow{
        .minimumEvents = 0, .minimumSpan = std::chrono::milliseconds{1000}, .maximumSpan = std::chrono::milliseconds{30000}};
    /// The fewest confidences a window needs before the policy trusts its mean.
    uint64_t minimumConfidences = 32;
    /// For testing: if positive, cycle every operator through its settings instead of following the policy.
    std::chrono::milliseconds cycle{0};
    bool cycleInt8 = false;
    /// If not empty, every decision is appended to `<prefix>_controller.csv`, and what compiling and freeing the runtimes
    /// of the operators cost to `<prefix>_switches.csv`.
    std::filesystem::path outputPrefix;
};

/// The worker's adaptive optimizer: a thread that periodically reads the runtime statistics of the worker's queries,
/// asks the `AdaptivePolicy` which inference operators should switch their batch size or model, and switches them through
/// their `InferenceOperatorControl`, without stopping their queries.
class AdaptiveController
{
public:
    AdaptiveController(
        std::shared_ptr<RuntimeStatisticsRegistry> registry,
        std::shared_ptr<const RuntimeStatisticsSampler> sampler,
        AdaptiveControllerConfiguration configuration);
    ~AdaptiveController();

    AdaptiveController(const AdaptiveController&) = delete;
    AdaptiveController& operator=(const AdaptiveController&) = delete;
    AdaptiveController(AdaptiveController&&) = delete;
    AdaptiveController& operator=(AdaptiveController&&) = delete;

    /// Evaluates every `interval` on a thread of its own.
    void start();

    /// One evaluation. Called by the controller's thread, and directly by tests.
    void evaluate();

private:
    void cycle(
        std::chrono::steady_clock::time_point now,
        const std::vector<std::pair<std::shared_ptr<InferenceOperatorControl>, QueryId>>& controls);
    void log(const AdaptiveDecision& decision, bool accepted, const WorkerSignals& worker, const InferenceOperatorSignals* signals);
    /// Writes the switch events of all operators seen so far, and forgets the logs of operators whose query ended.
    void drainSwitchLogs(const std::set<QueryId>& runningQueries);

    std::shared_ptr<RuntimeStatisticsRegistry> registry;
    std::shared_ptr<const RuntimeStatisticsSampler> sampler;
    AdaptiveControllerConfiguration configuration;

    std::mutex mutex;
    AdaptivePolicy policy;
    std::set<QueryId> knownQueries;
    /// For the cycling test mode: the position of every operator in its list of settings, and the last switch.
    std::map<std::pair<QueryId::Underlying, OperatorId::Underlying>, size_t> cyclePositions;
    std::chrono::steady_clock::time_point lastCycle;
    std::ofstream output;
    std::ofstream switchOutput;
    /// The switch logs of the operators, kept until their query ended and the last events were written.
    std::map<std::pair<QueryId::Underlying, OperatorId::Underlying>, std::shared_ptr<InferenceSwitchLog>> switchLogs;

    std::jthread thread;
};

}
