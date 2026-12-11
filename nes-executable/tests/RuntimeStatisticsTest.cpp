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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <thread>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <Util/Logger/LogLevel.hpp>
#include <Util/Logger/impl/NesLogger.hpp>
#include <gtest/gtest.h>
#include <BaseUnitTest.hpp>

namespace NES
{

namespace
{
using namespace std::chrono_literals;

/// A snapshot that only counts events, for testing window selection.
struct CountSnapshot
{
    uint64_t count = 0;

    [[nodiscard]] uint64_t events() const { return count; }

    CountSnapshot operator-(const CountSnapshot& earlier) const { return {count - earlier.count}; }
};

/// A history with one snapshot every `step`, counting `eventsPerStep` events per step.
std::deque<TimedSnapshot<CountSnapshot>> history(const size_t snapshots, const std::chrono::milliseconds step, const uint64_t eventsPerStep)
{
    std::deque<TimedSnapshot<CountSnapshot>> result;
    const auto start = std::chrono::steady_clock::time_point{};
    for (size_t index = 0; index < snapshots; ++index)
    {
        result.push_back({.time = start + (index * step), .counters = {index * eventsPerStep}});
    }
    return result;
}
}

class RuntimeStatisticsTest : public Testing::BaseUnitTest
{
public:
    static void SetUpTestSuite() { Logger::setupLogging("RuntimeStatisticsTest.log", LogLevel::LOG_DEBUG); }
};

TEST_F(RuntimeStatisticsTest, BatchBucketsArePowersOfTwo)
{
    EXPECT_EQ(batchBucket(0), 0);
    EXPECT_EQ(batchBucket(1), 0);
    EXPECT_EQ(batchBucket(2), 1);
    EXPECT_EQ(batchBucket(3), 2);
    EXPECT_EQ(batchBucket(4), 2);
    EXPECT_EQ(batchBucket(5), 3);
    EXPECT_EQ(batchBucket(8), 3);
    EXPECT_EQ(batchBucket(64), 6);
    EXPECT_EQ(batchBucket(65), 7);
    EXPECT_EQ(batchBucket(100000), InferenceOperatorSnapshot::NumberOfBatchBuckets - 1);
    for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
    {
        EXPECT_EQ(batchBucket(batchBucketLowerBound(bucket)), bucket);
    }
}

TEST_F(RuntimeStatisticsTest, LatencyBucketsAreContiguousAndNarrow)
{
    for (uint64_t millis = 0; millis < 8; ++millis)
    {
        EXPECT_EQ(latencyBucket(millis), millis);
    }
    for (size_t bucket = 0; bucket + 1 < LatencySnapshot::NumberOfBuckets; ++bucket)
    {
        const auto lower = latencyBucketLowerBound(bucket);
        const auto upper = latencyBucketLowerBound(bucket + 1);
        ASSERT_LT(lower, upper);
        EXPECT_EQ(latencyBucket(lower), bucket);
        EXPECT_EQ(latencyBucket(upper - 1), bucket);
        /// Each bucket is at most an eighth of its lower bound wide.
        EXPECT_LE((upper - lower) * 8, std::max<uint64_t>(lower, 8));
    }
    EXPECT_EQ(latencyBucket(UINT64_MAX), LatencySnapshot::NumberOfBuckets - 1);
}

TEST_F(RuntimeStatisticsTest, InferenceCountersSumOverWorkers)
{
    InferenceOperatorStatistics statistics(OperatorId(7), {.model = "deit", .batchSize = 8, .execution = "ACCURACY/DEFAULT"});
    statistics.setup(2);
    statistics.recordCall(WorkerThreadId(0), 8, 4ms);
    statistics.recordCall(WorkerThreadId(1), 3, 2ms);
    statistics.recordCall(WorkerThreadId(3), 1, 1ms); /// Shares the slot of worker 1.

    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.calls, 3);
    EXPECT_EQ(snapshot.records, 12);
    EXPECT_EQ(snapshot.modelNanos, 7'000'000);
    EXPECT_EQ(snapshot.callsPerBucket.at(batchBucket(8)), 1);
    EXPECT_EQ(snapshot.callsPerBucket.at(batchBucket(3)), 1);
    EXPECT_EQ(snapshot.callsPerBucket.at(batchBucket(1)), 1);
    EXPECT_EQ(snapshot.modelNanosPerBucket.at(batchBucket(8)), 4'000'000);

    const auto delta = statistics.snapshot() - snapshot;
    EXPECT_EQ(delta.calls, 0);
    EXPECT_EQ(delta.modelNanos, 0);
}

TEST_F(RuntimeStatisticsTest, InferenceCountersAreConsistentUnderConcurrentWorkers)
{
    constexpr size_t workers = 4;
    constexpr size_t callsPerWorker = 10000;
    InferenceOperatorStatistics statistics(OperatorId(1), {});
    statistics.setup(workers);
    {
        std::vector<std::jthread> threads;
        for (size_t worker = 0; worker < workers; ++worker)
        {
            threads.emplace_back(
                [&statistics, worker]
                {
                    for (size_t call = 0; call < callsPerWorker; ++call)
                    {
                        statistics.recordCall(WorkerThreadId(worker), 2, 1us);
                    }
                });
        }
    }
    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.calls, workers * callsPerWorker);
    EXPECT_EQ(snapshot.records, 2 * workers * callsPerWorker);
    EXPECT_EQ(snapshot.callsPerBucket.at(1), workers * callsPerWorker);
}

TEST_F(RuntimeStatisticsTest, LatencyQuantilesAreWeightedByTuples)
{
    SinkStatistics statistics(PipelineId(3));
    statistics.setup(1);
    /// 90 tuples at 10 ms, 10 tuples at 200 ms.
    statistics.recordBuffer(WorkerThreadId(0), 90, 10);
    statistics.recordBuffer(WorkerThreadId(0), 10, 200);

    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.buffers, 2);
    EXPECT_EQ(snapshot.tuples, 100);
    EXPECT_DOUBLE_EQ(snapshot.meanMillis(), 29.0);
    /// Within the bucket that holds 10 ms, [10, 11).
    EXPECT_GE(snapshot.quantileMillis(0.5), 10.0);
    EXPECT_LT(snapshot.quantileMillis(0.5), 11.0);
    /// Within the bucket that holds 200 ms, [192, 208).
    EXPECT_GE(snapshot.quantileMillis(0.95), 192.0);
    EXPECT_LT(snapshot.quantileMillis(0.95), 208.0);
    EXPECT_DOUBLE_EQ(LatencySnapshot{}.quantileMillis(0.99), 0.0);

    statistics.recordUnstampedBuffer(WorkerThreadId(0));
    const auto delta = statistics.snapshot() - snapshot;
    EXPECT_EQ(delta.unstampedBuffers, 1);
    EXPECT_EQ(delta.buffers, 0);
    EXPECT_EQ(delta.tuples, 0);
}

TEST_F(RuntimeStatisticsTest, WindowAdaptsToTheRateOfEvents)
{
    const WindowPolicy policy{.minimumEvents = 32, .minimumSpan = 500ms, .maximumSpan = 30000ms};

    /// High rate: 100 events per 100 ms, so the minimum span decides.
    const auto fast = selectWindow(history(100, 100ms, 100), policy);
    ASSERT_TRUE(fast.has_value());
    EXPECT_TRUE(fast->sufficient);
    EXPECT_EQ(fast->span, 500ms);
    EXPECT_EQ(fast->delta.count, 500);

    /// Low rate: 1 event per 100 ms, so the window grows until it covers 32 events.
    const auto slow = selectWindow(history(100, 100ms, 1), policy);
    ASSERT_TRUE(slow.has_value());
    EXPECT_TRUE(slow->sufficient);
    EXPECT_EQ(slow->span, 3200ms);
    EXPECT_EQ(slow->delta.count, 32);

    /// Too few events within the maximum span: the window is the maximum span and insufficient.
    const auto idle = selectWindow(history(400, 100ms, 0), policy);
    ASSERT_TRUE(idle.has_value());
    EXPECT_FALSE(idle->sufficient);
    EXPECT_EQ(idle->span, 30000ms);

    /// A short history is used as far as it goes.
    const auto young = selectWindow(history(3, 100ms, 0), policy);
    ASSERT_TRUE(young.has_value());
    EXPECT_FALSE(young->sufficient);
    EXPECT_EQ(young->span, 200ms);

    EXPECT_FALSE(selectWindow(history(1, 100ms, 1), policy).has_value());
}

TEST_F(RuntimeStatisticsTest, RegistryRegistersOnceAndForgetsRemovedQueries)
{
    RuntimeStatisticsRegistry registry;
    auto inference = std::make_shared<InferenceOperatorStatistics>(OperatorId(1), InferenceOperatorConfiguration{});
    auto sink = std::make_shared<SinkStatistics>(PipelineId(2));
    registry.registerInferenceOperator(QueryId(1), inference);
    registry.registerInferenceOperator(QueryId(1), inference);
    registry.registerSink(QueryId(1), sink);

    auto collected = registry.collect();
    ASSERT_EQ(collected.size(), 1);
    EXPECT_EQ(collected.at(QueryId(1)).inferenceOperators.size(), 1);
    EXPECT_EQ(collected.at(QueryId(1)).sinks.size(), 1);

    registry.removeQuery(QueryId(1));
    EXPECT_TRUE(registry.collect().empty());
}

}
