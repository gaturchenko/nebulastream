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
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/PipelineStatistics.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <RuntimeStatistics/WorkerStatistics.hpp>
#include <BackpressureManager.hpp>
#include <QueryEngineStatisticListener.hpp>

namespace NES
{

struct RuntimeStatisticsSamplerConfiguration
{
    /// How often the cumulative counters are snapshotted. This only bounds the time resolution of the windows: the
    /// windows themselves adapt to the rate of their events (see `WindowPolicy`).
    std::chrono::milliseconds interval{100};
    /// How long snapshots are kept. Should cover the maximum span of the windows that are read.
    std::chrono::milliseconds retention{60000};
    /// The windows the CSV output reports.
    WindowPolicy window;
    /// If not empty, every sample is appended to `<prefix>_{inference,latency,pipeline,backpressure,worker}.csv`.
    std::filesystem::path outputPrefix;
};

/// Snapshots the runtime statistics of a worker's queries periodically and keeps their recent history, from which it
/// computes statistics over windows that adapt to the rate of each operator.
/// It learns from the query engine's events when a query has ended, takes a last sample of it, and forgets it.
class RuntimeStatisticsSampler final : public QueryEngineStatisticListener
{
public:
    RuntimeStatisticsSampler(std::shared_ptr<RuntimeStatisticsRegistry> registry, RuntimeStatisticsSamplerConfiguration configuration);
    ~RuntimeStatisticsSampler() override;

    RuntimeStatisticsSampler(const RuntimeStatisticsSampler&) = delete;
    RuntimeStatisticsSampler& operator=(const RuntimeStatisticsSampler&) = delete;
    RuntimeStatisticsSampler(RuntimeStatisticsSampler&&) = delete;
    RuntimeStatisticsSampler& operator=(RuntimeStatisticsSampler&&) = delete;

    /// The prefix of the CSV files this sampler writes, which differs from the configured one for the second and later
    /// samplers of a process. Empty if it writes none.
    [[nodiscard]] const std::filesystem::path& getOutputPrefix() const { return outputPrefix; }

    /// Starts sampling every `interval` on a thread of its own.
    void start();

    /// Takes one sample of all registered statistics now. Called by the sampling thread, and directly by tests.
    void sample();

    void onEvent(Event event) override;

    /// The window over the history of an inference operator that `policy` selects, none if it has fewer than two samples.
    [[nodiscard]] std::optional<StatisticsWindow<InferenceOperatorSnapshot>>
    inferenceWindow(QueryId queryId, OperatorId operatorId, const WindowPolicy& policy) const;

    /// Like `inferenceWindow`, but only over the snapshots of the setting the operator runs now, so a window never mixes
    /// two settings. None until the setting has two snapshots.
    [[nodiscard]] std::optional<StatisticsWindow<InferenceOperatorSnapshot>>
    inferenceWindowOfCurrentSetting(QueryId queryId, OperatorId operatorId, const WindowPolicy& policy) const;

    /// The window over the latency history of a sink that `policy` selects.
    [[nodiscard]] std::optional<StatisticsWindow<LatencySnapshot>>
    latencyWindow(QueryId queryId, PipelineId pipelineId, const WindowPolicy& policy) const;

    /// The window over the history of a pipeline that `policy` selects.
    [[nodiscard]] std::optional<StatisticsWindow<PipelineSnapshot>>
    pipelineWindow(QueryId queryId, PipelineId pipelineId, const WindowPolicy& policy) const;

    /// The window over how long backpressure blocked a source of a query that `policy` selects.
    [[nodiscard]] std::optional<StatisticsWindow<SourceBackpressureSnapshot>>
    backpressureWindow(QueryId queryId, OriginId source, const WindowPolicy& policy) const;

    /// The window over the history of the worker that `policy` selects. Its current values, e.g., the queue lengths, are those of the latest sample.
    [[nodiscard]] std::optional<StatisticsWindow<WorkerSnapshot>> workerWindow(const WindowPolicy& policy) const;

private:
    template <typename Statistics, typename Snapshot>
    struct Series
    {
        std::shared_ptr<Statistics> statistics;
        std::deque<TimedSnapshot<Snapshot>> history;
    };

    struct QuerySeries
    {
        std::map<OperatorId, Series<InferenceOperatorStatistics, InferenceOperatorSnapshot>> inferenceOperators;
        std::map<PipelineId, Series<SinkStatistics, LatencySnapshot>> sinks;
        std::map<PipelineId, Series<PipelineStatistics, PipelineSnapshot>> pipelines;
        std::map<OriginId, std::deque<TimedSnapshot<SourceBackpressureSnapshot>>> sources;
    };

    void openOutput();
    void writeInferenceRow(
        std::chrono::system_clock::time_point time,
        QueryId queryId,
        const Series<InferenceOperatorStatistics, InferenceOperatorSnapshot>& series);
    void writeLatencyRow(
        std::chrono::system_clock::time_point time,
        QueryId queryId,
        PipelineId pipelineId,
        const Series<SinkStatistics, LatencySnapshot>& series);
    void writePipelineRow(
        std::chrono::system_clock::time_point time,
        QueryId queryId,
        PipelineId pipelineId,
        const std::deque<TimedSnapshot<PipelineSnapshot>>& history);
    void writeBackpressureRow(
        std::chrono::system_clock::time_point time,
        QueryId queryId,
        OriginId source,
        const std::deque<TimedSnapshot<SourceBackpressureSnapshot>>& history);
    void writeWorkerRow(std::chrono::system_clock::time_point time);

    /// Backpressure blocks rarely, so its windows are only bounded in time, not in events.
    [[nodiscard]] WindowPolicy backpressurePolicy() const;

    std::shared_ptr<RuntimeStatisticsRegistry> registry;
    RuntimeStatisticsSamplerConfiguration configuration;
    std::filesystem::path outputPrefix;

    mutable std::mutex mutex;
    std::unordered_map<QueryId, QuerySeries> queries;
    std::deque<TimedSnapshot<WorkerSnapshot>> worker;
    std::ofstream inferenceOutput;
    std::ofstream latencyOutput;
    std::ofstream pipelineOutput;
    std::ofstream backpressureOutput;
    std::ofstream workerOutput;

    /// The queries that ended since the last sample. Written by the worker threads that report the end.
    std::mutex endedMutex;
    std::vector<QueryId> ended;

    std::jthread thread;
};

}
