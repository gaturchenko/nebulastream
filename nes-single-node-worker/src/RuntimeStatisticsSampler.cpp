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
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <Util/Logger/Logger.hpp>
#include <Util/Overloaded.hpp>
#include <fmt/format.h>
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
    inferenceOutput << "time_ms,query,operator,model,batch_size,execution,calls,records,model_ns";
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
    {
        inferenceOutput << ",calls_b" << batchBucketLowerBound(bucket);
    }
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
    {
        inferenceOutput << ",model_ns_b" << batchBucketLowerBound(bucket);
    }
    inferenceOutput << ",window_s,window_sufficient,calls_per_s,records_per_s,mean_batch,model_ms_per_call,concurrency\n";

    open(latencyOutput, "_latency.csv");
    latencyOutput
        << "time_ms,query,pipeline,buffers,tuples,unstamped_buffers,window_s,window_sufficient,tuples_per_s,mean_ms,p50_ms,p95_ms,p99_ms\n";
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
    }
    for (const auto queryId : endedQueries)
    {
        registry->removeQuery(queryId);
        queries.erase(queryId);
    }
    inferenceOutput.flush();
    latencyOutput.flush();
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
        "{},{},{},{},{},{},{},{},{}",
        epochMillis(time),
        queryId,
        series.statistics->getOperatorId(),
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
    latencyOutput << row << '\n';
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
