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

#include <RuntimeStatisticsSampler.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/PipelineStatistics.hpp>
#include <RuntimeStatistics/ProcessMemory.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <RuntimeStatistics/WorkerStatistics.hpp>
#include <Util/Logger/Logger.hpp>
#include <Util/Overloaded.hpp>
#include <fmt/format.h>
#include <BackpressureManager.hpp>
#include <ErrorHandling.hpp>
#include <QueryEngineStatisticListener.hpp>

namespace NES
{

namespace
{
template <typename Snapshot>
void append(std::deque<TimedSnapshot<Snapshot>>& history, TimedSnapshot<Snapshot> snapshot, const std::chrono::milliseconds retention)
{
    history.push_back(std::move(snapshot));
    /// Keeps the newest snapshot that is older than the retention, so a window may span the whole retention.
    while (history.size() > 2 && history.back().time - history[1].time >= retention)
    {
        history.pop_front();
    }
}

int64_t epochMillis(const std::chrono::system_clock::time_point time)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(time.time_since_epoch()).count();
}

/// CSV fields must not contain the separator.
std::string csvField(std::string value)
{
    std::ranges::replace(value, ',', ';');
    return value;
}

/// Distinguishes the outputs of several workers in one process, e.g., the embedded workers of the systests.
/// The first worker of a process writes to the plain prefix.
std::filesystem::path uniqueOutputPrefix(const std::filesystem::path& prefix)
{
    static std::atomic<uint64_t> instances{0};
    const auto instance = instances.fetch_add(1);
    if (instance == 0)
    {
        return prefix;
    }
    auto unique = prefix;
    unique += fmt::format("_{}", instance);
    return unique;
}

double perSecond(const uint64_t count, const double seconds)
{
    return seconds > 0 ? static_cast<double>(count) / seconds : 0.0;
}

/// A current value for the CSV output, empty if it is unknown (-1).
std::string knownOrEmpty(const int64_t value)
{
    return value < 0 ? std::string{} : std::to_string(value);
}
}

RuntimeStatisticsSampler::RuntimeStatisticsSampler(
    std::shared_ptr<RuntimeStatisticsRegistry> registry, RuntimeStatisticsSamplerConfiguration configuration)
    : registry(std::move(registry)), configuration(std::move(configuration))
{
    PRECONDITION(this->registry != nullptr, "the sampler needs a registry");
    PRECONDITION(this->configuration.interval.count() > 0, "the sampling interval must be positive");
    openOutput();
}

RuntimeStatisticsSampler::~RuntimeStatisticsSampler()
{
    if (thread.joinable())
    {
        thread.request_stop();
        thread.join();
    }
    /// The last sample, so the output covers the queries up to the end of the worker.
    try
    {
        sample();
    }
    catch (...)
    {
        tryLogCurrentException();
    }
}

void RuntimeStatisticsSampler::openOutput()
{
    if (configuration.outputPrefix.empty())
    {
        return;
    }
    const auto prefix = uniqueOutputPrefix(configuration.outputPrefix);
    outputPrefix = prefix;
    const auto open = [&prefix](std::ofstream& output, const std::string& suffix)
    {
        auto path = prefix;
        path += suffix;
        output.open(path, std::ios::out | std::ios::trunc);
        if (!output)
        {
            throw CannotOpenSink("Cannot open the runtime statistics output {}", path.string());
        }
        NES_INFO("Writing runtime statistics to {}", path.string());
    };
    open(inferenceOutput, "_inference.csv");
    inferenceOutput << "time_ms,query,operator,pipeline,model,batch_size,execution,calls,records,model_ns";
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
    {
        inferenceOutput << ",calls_b" << batchBucketLowerBound(bucket);
    }
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
    {
        inferenceOutput << ",model_ns_b" << batchBucketLowerBound(bucket);
    }
    inferenceOutput << ",window_s,window_sufficient,calls_per_s,records_per_s,mean_batch,model_ms_per_call,concurrency";
    /// Confidence and gathering: cumulative counters, then their windowed statistics.
    inferenceOutput << ",confidence_field,confidences,invalid_confidences,gathered_batches,partial_batches,gather_ns";
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfConfidenceBuckets; ++bucket)
    {
        inferenceOutput << fmt::format(",conf_b{:02}", bucket * 100 / InferenceOperatorSnapshot::NumberOfConfidenceBuckets);
    }
    inferenceOutput << ",conf_mean,conf_p10,conf_p50,conf_below_50,gather_ms_mean,active_batch_size,active_int8,epoch\n";

    open(latencyOutput, "_latency.csv");
    latencyOutput << "time_ms,query,pipeline,buffers,tuples,unstamped_buffers,window_s,window_sufficient,tuples_per_s,mean_ms,p50_ms,"
                     "p95_ms,p99_ms,watermark_ms,watermark_lag_ms,watermark_rate\n";

    open(pipelineOutput, "_pipeline.csv");
    pipelineOutput << "time_ms,query,pipeline,tasks,tuples,busy_ns,window_s,window_sufficient,tasks_per_s,tuples_per_s,busy_cores,"
                      "us_per_task\n";

    open(backpressureOutput, "_backpressure.csv");
    backpressureOutput << "time_ms,query,source,blocked_waits,blocked_ns,window_s,blocked_fraction\n";

    open(workerOutput, "_worker.csv");
    workerOutput << "time_ms,threads,tasks,busy_ns,queued_internal,queued_admission,buffers_available,buffers_pooled,buffers_unpooled,"
                    "rss_bytes,window_s,window_sufficient,tasks_per_s,utilization\n";
}

WindowPolicy RuntimeStatisticsSampler::backpressurePolicy() const
{
    return {.minimumEvents = 0, .minimumSpan = configuration.window.minimumSpan, .maximumSpan = configuration.window.maximumSpan};
}

void RuntimeStatisticsSampler::start()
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
                    sample();
                }
                catch (...)
                {
                    tryLogCurrentException();
                }
            }
        });
}

void RuntimeStatisticsSampler::onEvent(Event event)
{
    std::visit(
        Overloaded{
            [this](const QueryStop& stop)
            {
                const std::scoped_lock lock(endedMutex);
                ended.push_back(stop.queryId);
            },
            [this](const QueryFail& fail)
            {
                const std::scoped_lock lock(endedMutex);
                ended.push_back(fail.queryId);
            },
            [](const auto&) { }},
        event);
}

void RuntimeStatisticsSampler::sample()
{
    /// Taken before the snapshots, so the last sample of an ended query is taken after it ended.
    std::vector<QueryId> endedQueries;
    {
        const std::scoped_lock lock(endedMutex);
        endedQueries.swap(ended);
    }

    const auto registered = registry->collect();
    const auto now = std::chrono::steady_clock::now();
    const auto wallClock = std::chrono::system_clock::now();

    const std::scoped_lock lock(mutex);
    for (const auto& [queryId, statistics] : registered)
    {
        auto& query = queries[queryId];
        for (const auto& inferenceOperator : statistics.inferenceOperators)
        {
            auto& series = query.inferenceOperators[inferenceOperator->getOperatorId()];
            series.statistics = inferenceOperator;
            append(series.history, {.time = now, .counters = inferenceOperator->snapshot()}, configuration.retention);
            writeInferenceRow(wallClock, queryId, series);
        }
        for (const auto& sink : statistics.sinks)
        {
            auto& series = query.sinks[sink->getPipelineId()];
            series.statistics = sink;
            append(series.history, {.time = now, .counters = sink->snapshot()}, configuration.retention);
            writeLatencyRow(wallClock, queryId, sink->getPipelineId(), series);
        }
        for (const auto& pipeline : statistics.pipelines)
        {
            auto& series = query.pipelines[pipeline->getPipelineId()];
            series.statistics = pipeline;
            append(series.history, {.time = now, .counters = pipeline->snapshot()}, configuration.retention);
            writePipelineRow(wallClock, queryId, pipeline->getPipelineId(), series.history);
        }
        if (statistics.backpressure != nullptr)
        {
            for (const auto& source : statistics.backpressure->blockedTimes())
            {
                auto& history = query.sources[source.source];
                append(history, {.time = now, .counters = source}, configuration.retention);
                writeBackpressureRow(wallClock, queryId, source.source, history);
            }
        }
    }
    auto workerSnapshot = registry->getWorkerStatistics().snapshot();
    workerSnapshot.residentBytes = residentMemoryBytes();
    append(worker, {.time = now, .counters = workerSnapshot}, configuration.retention);
    writeWorkerRow(wallClock);

    for (const auto queryId : endedQueries)
    {
        registry->removeQuery(queryId);
        queries.erase(queryId);
    }
    for (auto* output : {&inferenceOutput, &latencyOutput, &pipelineOutput, &backpressureOutput, &workerOutput})
    {
        output->flush();
    }
}

void RuntimeStatisticsSampler::writeInferenceRow(
    const std::chrono::system_clock::time_point time,
    const QueryId queryId,
    const Series<InferenceOperatorStatistics, InferenceOperatorSnapshot>& series)
{
    if (!inferenceOutput.is_open())
    {
        return;
    }
    const auto& configurationOfOperator = series.statistics->getConfiguration();
    const auto& counters = series.history.back().counters;
    auto row = fmt::format(
        "{},{},{},{},{},{},{},{},{},{}",
        epochMillis(time),
        queryId,
        series.statistics->getOperatorId(),
        series.statistics->getPipelineId(),
        csvField(configurationOfOperator.model),
        configurationOfOperator.batchSize,
        csvField(configurationOfOperator.execution),
        counters.calls,
        counters.records,
        counters.modelNanos);
    for (const auto calls : counters.callsPerBucket)
    {
        row += fmt::format(",{}", calls);
    }
    for (const auto nanos : counters.modelNanosPerBucket)
    {
        row += fmt::format(",{}", nanos);
    }
    if (const auto window = selectWindow(series.history, configuration.window))
    {
        const auto& delta = window->delta;
        const auto seconds = window->seconds();
        row += fmt::format(
            ",{:.3f},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f}",
            seconds,
            window->sufficient ? 1 : 0,
            perSecond(delta.calls, seconds),
            perSecond(delta.records, seconds),
            delta.calls > 0 ? static_cast<double>(delta.records) / static_cast<double>(delta.calls) : 0.0,
            delta.calls > 0 ? static_cast<double>(delta.modelNanos) / 1e6 / static_cast<double>(delta.calls) : 0.0,
            seconds > 0 ? static_cast<double>(delta.modelNanos) / 1e9 / seconds : 0.0);
    }
    else
    {
        row += ",,,,,,,";
    }
    const auto& confidence = configurationOfOperator.confidence;
    row += fmt::format(
        ",{},{},{},{},{},{}",
        confidence.has_value() ? csvField(confidence->field) : std::string{},
        counters.confidences,
        counters.invalidConfidences,
        counters.gatheredBatches,
        counters.partialBatches,
        counters.gatherNanos);
    for (const auto confidences : counters.confidencesPerBucket)
    {
        row += fmt::format(",{}", confidences);
    }
    const auto window = selectWindow(series.history, configuration.window);
    if (window.has_value() && window->delta.confidences > 0)
    {
        const auto& delta = window->delta;
        row += fmt::format(
            ",{:.4f},{:.4f},{:.4f},{:.4f}",
            delta.meanConfidence(),
            delta.confidenceQuantile(0.1),
            delta.confidenceQuantile(0.5),
            delta.fractionBelow(0.5));
    }
    else
    {
        row += ",,,,";
    }
    if (window.has_value() && window->delta.gatheredBatches > 0)
    {
        row += fmt::format(
            ",{:.3f}", static_cast<double>(window->delta.gatherNanos) / 1e6 / static_cast<double>(window->delta.gatheredBatches));
    }
    else
    {
        row += ",";
    }
    row += fmt::format(",{},{},{}", counters.activeBatchSize, counters.activeInt8 ? 1 : 0, counters.epoch);
    inferenceOutput << row << '\n';
}

void RuntimeStatisticsSampler::writeLatencyRow(
    const std::chrono::system_clock::time_point time,
    const QueryId queryId,
    const PipelineId pipelineId,
    const Series<SinkStatistics, LatencySnapshot>& series)
{
    if (!latencyOutput.is_open())
    {
        return;
    }
    const auto& counters = series.history.back().counters;
    auto row = fmt::format(
        "{},{},{},{},{},{}", epochMillis(time), queryId, pipelineId, counters.buffers, counters.tuples, counters.unstampedBuffers);
    if (const auto window = selectWindow(series.history, configuration.window))
    {
        const auto& delta = window->delta;
        row += fmt::format(
            ",{:.3f},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f}",
            window->seconds(),
            window->sufficient ? 1 : 0,
            perSecond(delta.tuples, window->seconds()),
            delta.meanMillis(),
            delta.quantileMillis(0.5),
            delta.quantileMillis(0.95),
            delta.quantileMillis(0.99));
    }
    else
    {
        row += ",,,,,,,";
    }
    /// The lag is only meaningful if the event time of the query is wall-clock time, e.g., an ingestion timestamp.
    const auto watermark = counters.watermark;
    row += watermark == 0 ? std::string{",,"} : fmt::format(",{},{}", watermark, epochMillis(time) - static_cast<int64_t>(watermark));
    if (const auto window = selectWindow(series.history, configuration.window); window && window->seconds() > 0)
    {
        /// Event-time seconds per wall-clock second: below 1, the query falls behind a source that produces in real time.
        row += fmt::format(",{:.3f}", static_cast<double>(window->delta.watermark) / 1000.0 / window->seconds());
    }
    else
    {
        row += ",";
    }
    latencyOutput << row << '\n';
}

void RuntimeStatisticsSampler::writePipelineRow(
    const std::chrono::system_clock::time_point time,
    const QueryId queryId,
    const PipelineId pipelineId,
    const std::deque<TimedSnapshot<PipelineSnapshot>>& history)
{
    if (!pipelineOutput.is_open())
    {
        return;
    }
    const auto& counters = history.back().counters;
    auto row
        = fmt::format("{},{},{},{},{},{}", epochMillis(time), queryId, pipelineId, counters.tasks, counters.tuples, counters.busyNanos);
    if (const auto window = selectWindow(history, configuration.window))
    {
        const auto& delta = window->delta;
        const auto seconds = window->seconds();
        row += fmt::format(
            ",{:.3f},{},{:.3f},{:.3f},{:.3f},{:.3f}",
            seconds,
            window->sufficient ? 1 : 0,
            perSecond(delta.tasks, seconds),
            perSecond(delta.tuples, seconds),
            seconds > 0 ? static_cast<double>(delta.busyNanos) / 1e9 / seconds : 0.0,
            delta.tasks > 0 ? static_cast<double>(delta.busyNanos) / 1e3 / static_cast<double>(delta.tasks) : 0.0);
    }
    else
    {
        row += ",,,,,,";
    }
    pipelineOutput << row << '\n';
}

void RuntimeStatisticsSampler::writeBackpressureRow(
    const std::chrono::system_clock::time_point time,
    const QueryId queryId,
    const OriginId source,
    const std::deque<TimedSnapshot<SourceBackpressureSnapshot>>& history)
{
    if (!backpressureOutput.is_open())
    {
        return;
    }
    const auto& counters = history.back().counters;
    auto row = fmt::format("{},{},{},{},{}", epochMillis(time), queryId, source, counters.blockedWaits, counters.blockedNanos);
    if (const auto window = selectWindow(history, backpressurePolicy()))
    {
        const auto seconds = window->seconds();
        row += fmt::format(",{:.3f},{:.4f}", seconds, seconds > 0 ? static_cast<double>(window->delta.blockedNanos) / 1e9 / seconds : 0.0);
    }
    else
    {
        row += ",,";
    }
    backpressureOutput << row << '\n';
}

void RuntimeStatisticsSampler::writeWorkerRow(const std::chrono::system_clock::time_point time)
{
    if (!workerOutput.is_open())
    {
        return;
    }
    const auto& counters = worker.back().counters;
    auto row = fmt::format(
        "{},{},{},{},{},{},{},{},{},{}",
        epochMillis(time),
        knownOrEmpty(counters.threads),
        counters.tasks,
        counters.busyNanos,
        knownOrEmpty(counters.queuedInternalTasks),
        knownOrEmpty(counters.queuedAdmissionTasks),
        knownOrEmpty(counters.availableBuffers),
        knownOrEmpty(counters.pooledBuffers),
        knownOrEmpty(counters.unpooledBuffers),
        knownOrEmpty(counters.residentBytes));
    if (const auto window = selectWindow(worker, configuration.window))
    {
        const auto& delta = window->delta;
        const auto seconds = window->seconds();
        row += fmt::format(",{:.3f},{},{:.3f},", seconds, window->sufficient ? 1 : 0, perSecond(delta.tasks, seconds));
        /// The thread count is unknown without the reader of the current values, e.g., in the last sample after the query engine was destroyed.
        if (const auto capacity = seconds * static_cast<double>(counters.threads); capacity > 0)
        {
            row += fmt::format("{:.4f}", static_cast<double>(delta.busyNanos) / 1e9 / capacity);
        }
    }
    else
    {
        row += ",,,,";
    }
    workerOutput << row << '\n';
}

std::optional<StatisticsWindow<InferenceOperatorSnapshot>>
RuntimeStatisticsSampler::inferenceWindow(const QueryId queryId, const OperatorId operatorId, const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    const auto query = queries.find(queryId);
    if (query == queries.end())
    {
        return std::nullopt;
    }
    const auto series = query->second.inferenceOperators.find(operatorId);
    if (series == query->second.inferenceOperators.end())
    {
        return std::nullopt;
    }
    return selectWindow(series->second.history, policy);
}

std::optional<StatisticsWindow<InferenceOperatorSnapshot>> RuntimeStatisticsSampler::inferenceWindowOfCurrentSetting(
    const QueryId queryId, const OperatorId operatorId, const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    const auto query = queries.find(queryId);
    if (query == queries.end())
    {
        return std::nullopt;
    }
    const auto series = query->second.inferenceOperators.find(operatorId);
    if (series == query->second.inferenceOperators.end() || series->second.history.empty())
    {
        return std::nullopt;
    }
    const auto& history = series->second.history;
    const auto epoch = history.back().counters.epoch;
    const auto first
        = std::ranges::find_if(history | std::views::reverse, [epoch](const auto& snapshot) { return snapshot.counters.epoch != epoch; });
    const std::deque<TimedSnapshot<InferenceOperatorSnapshot>> current(first.base(), history.end());
    return selectWindow(current, policy);
}

std::optional<StatisticsWindow<PipelineSnapshot>>
RuntimeStatisticsSampler::pipelineWindow(const QueryId queryId, const PipelineId pipelineId, const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    const auto query = queries.find(queryId);
    if (query == queries.end())
    {
        return std::nullopt;
    }
    const auto series = query->second.pipelines.find(pipelineId);
    if (series == query->second.pipelines.end())
    {
        return std::nullopt;
    }
    return selectWindow(series->second.history, policy);
}

std::optional<StatisticsWindow<SourceBackpressureSnapshot>>
RuntimeStatisticsSampler::backpressureWindow(const QueryId queryId, const OriginId source, const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    const auto query = queries.find(queryId);
    if (query == queries.end())
    {
        return std::nullopt;
    }
    const auto history = query->second.sources.find(source);
    if (history == query->second.sources.end())
    {
        return std::nullopt;
    }
    return selectWindow(history->second, policy);
}

std::optional<StatisticsWindow<WorkerSnapshot>> RuntimeStatisticsSampler::workerWindow(const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    return selectWindow(worker, policy);
}

std::optional<StatisticsWindow<LatencySnapshot>>
RuntimeStatisticsSampler::latencyWindow(const QueryId queryId, const PipelineId pipelineId, const WindowPolicy& policy) const
{
    const std::scoped_lock lock(mutex);
    const auto query = queries.find(queryId);
    if (query == queries.end())
    {
        return std::nullopt;
    }
    const auto series = query->second.sinks.find(pipelineId);
    if (series == query->second.sinks.end())
    {
        return std::nullopt;
    }
    return selectWindow(series->second.history, policy);
}

}
