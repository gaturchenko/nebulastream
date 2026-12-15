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
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <RuntimeStatistics/AdaptivePolicy.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/PipelineStatistics.hpp>
#include <RuntimeStatistics/RuntimeStatisticsRegistry.hpp>
#include <RuntimeStatistics/SinkStatistics.hpp>
#include <RuntimeStatistics/StatisticsWindow.hpp>
#include <RuntimeStatistics/WorkerStatistics.hpp>
#include <Time/Timestamp.hpp>
#include <Util/Logger/LogLevel.hpp>
#include <Util/Logger/impl/NesLogger.hpp>
#include <gtest/gtest.h>
#include <BackpressureManager.hpp>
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
    InferenceOperatorStatistics statistics(
        OperatorId(7), {.model = "deit", .batchSize = 8, .execution = "ACCURACY/DEFAULT", .confidence = std::nullopt});
    statistics.setup(2);
    statistics.setPipelineId(PipelineId(4));
    statistics.recordCall(WorkerThreadId(0), 8, 4ms);
    statistics.recordCall(WorkerThreadId(1), 3, 2ms);
    statistics.recordCall(WorkerThreadId(3), 1, 1ms); /// Shares the slot of worker 1.

    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(statistics.getPipelineId(), PipelineId(4));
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

    auto pipeline = std::make_shared<PipelineStatistics>(PipelineId(3), 1);
    registry.registerPipeline(QueryId(2), pipeline);
    registry.registerPipeline(QueryId(2), pipeline);
    registry.registerBackpressure(QueryId(2), std::make_shared<BackpressureManager>(std::vector{OriginId(1)}, OriginMaps{}));
    collected = registry.collect();
    EXPECT_EQ(collected.at(QueryId(2)).pipelines.size(), 1);
    EXPECT_NE(collected.at(QueryId(2)).backpressure, nullptr);
}

TEST_F(RuntimeStatisticsTest, ConfidencesAreReadFromTheOutputTensor)
{
    /// Outputs (label FLOAT32, prob FLOAT32): the confidence is the second float of every 8-byte slot.
    InferenceOperatorStatistics statistics(
        OperatorId(1),
        {.model = "",
         .batchSize = 4,
         .execution = "",
         .confidence = ConfidenceLocation{.field = "PROB", .offset = sizeof(float), .stride = 8}});
    statistics.setup(1);
    const std::vector<float> output{
        3.0F, 0.95F, 1.0F, 0.3F, 2.0F, 1.0F, 0.0F, std::numeric_limits<float>::quiet_NaN(), 7.0F, 0.42F /* padding */};
    std::vector<int8_t> tensor(output.size() * sizeof(float));
    std::memcpy(tensor.data(), output.data(), tensor.size());
    statistics.recordConfidences(WorkerThreadId(0), tensor.data(), 4);

    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.confidences, 3);
    EXPECT_EQ(snapshot.invalidConfidences, 1);
    EXPECT_NEAR(snapshot.meanConfidence(), (0.95 + 0.3 + 1.0) / 3, 1e-6);
    EXPECT_EQ(snapshot.confidencesPerBucket.at(confidenceBucket(0.3F)), 1);
    EXPECT_EQ(snapshot.confidencesPerBucket.back(), 2); /// 0.95 and 1.0.
    EXPECT_NEAR(snapshot.fractionBelow(0.5), 1.0 / 3, 1e-9);
    EXPECT_GE(snapshot.confidenceQuantile(0.1), 0.3);
    EXPECT_LT(snapshot.confidenceQuantile(0.1), 0.35);
    EXPECT_GE(snapshot.confidenceQuantile(0.9), 0.95);

    /// Without a confidence field, nothing is read.
    InferenceOperatorStatistics without(OperatorId(2), {});
    without.setup(1);
    without.recordConfidences(WorkerThreadId(0), tensor.data(), 4);
    EXPECT_EQ(without.snapshot().confidences, 0);
}

TEST_F(RuntimeStatisticsTest, GatheredBatchesCountPartialOnes)
{
    InferenceOperatorStatistics statistics(OperatorId(1), {.model = "", .batchSize = 4, .execution = "", .confidence = std::nullopt});
    statistics.setup(1);
    statistics.recordGatheredBatch(WorkerThreadId(0), true, 10ms);
    statistics.recordGatheredBatch(WorkerThreadId(0), false, 30ms);
    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.gatheredBatches, 2);
    EXPECT_EQ(snapshot.partialBatches, 1);
    EXPECT_EQ(snapshot.gatherNanos, 40'000'000);
}

TEST_F(RuntimeStatisticsTest, PipelineCountersSumOverWorkers)
{
    PipelineStatistics statistics(PipelineId(5), 2);
    statistics.recordTask(WorkerThreadId(0), 100, 3ms);
    statistics.recordTask(WorkerThreadId(1), 50, 1ms);
    statistics.recordTask(WorkerThreadId(2), 0, 1ms); /// Shares the slot of worker 0.

    const auto snapshot = statistics.snapshot();
    EXPECT_EQ(snapshot.tasks, 3);
    EXPECT_EQ(snapshot.tuples, 150);
    EXPECT_EQ(snapshot.busyNanos, 5'000'000);
    EXPECT_EQ((statistics.snapshot() - snapshot).tasks, 0);
}

TEST_F(RuntimeStatisticsTest, WorkerWindowKeepsTheLatestCurrentValues)
{
    WorkerStatistics statistics;
    statistics.setup(2);
    int64_t queued = 7;
    statistics.setCurrentValuesReader([&queued](WorkerSnapshot& snapshot) { snapshot.queuedInternalTasks = queued; });
    statistics.startTask(WorkerThreadId(0));
    statistics.finishTask(WorkerThreadId(0));
    const auto earlier = statistics.snapshot();
    EXPECT_EQ(earlier.tasks, 1);
    EXPECT_EQ(earlier.queuedInternalTasks, 7);

    /// A task in progress counts its elapsed time before it finishes.
    queued = 3;
    statistics.startTask(WorkerThreadId(1));
    std::this_thread::sleep_for(20ms);
    const auto during = statistics.snapshot() - earlier;
    EXPECT_EQ(during.tasks, 0);
    EXPECT_GE(during.busyNanos, 20'000'000);
    statistics.finishTask(WorkerThreadId(1));
    const auto delta = statistics.snapshot() - earlier;
    EXPECT_EQ(delta.tasks, 1);
    EXPECT_GE(delta.busyNanos, during.busyNanos);
    EXPECT_EQ(delta.queuedInternalTasks, 3);
    EXPECT_EQ(delta.availableBuffers, -1);

    statistics.resetCurrentValuesReader();
    EXPECT_EQ(statistics.snapshot().queuedInternalTasks, -1);
}

TEST_F(RuntimeStatisticsTest, SinkWatermarkIsTheMaximumAndAdvancesInWindows)
{
    SinkStatistics statistics(PipelineId(3));
    statistics.setup(2);
    statistics.recordWatermark(WorkerThreadId(0), 1000);
    statistics.recordWatermark(WorkerThreadId(1), 1500);
    statistics.recordWatermark(WorkerThreadId(0), 900); /// Out of order: ignored.
    statistics.recordWatermark(WorkerThreadId(1), Timestamp::INVALID_VALUE); /// End of stream: ignored.
    statistics.recordWatermark(WorkerThreadId(1), Timestamp::INFINITE_VALUE);
    const auto earlier = statistics.snapshot();
    EXPECT_EQ(earlier.watermark, 1500);

    statistics.recordWatermark(WorkerThreadId(0), 2500);
    EXPECT_EQ((statistics.snapshot() - earlier).watermark, 1000);
    EXPECT_EQ((earlier - earlier).watermark, 0);
}

TEST_F(RuntimeStatisticsTest, BackpressureCountsBlockedTimeIncludingWaitsInProgress)
{
    const auto source = OriginId(1);
    BackpressureManager manager({source}, OriginMaps{});
    const auto listener = manager.getListener(source);
    ASSERT_EQ(manager.blockedTimes().size(), 1);
    EXPECT_EQ(manager.blockedTimes().front().blockedWaits, 0);

    /// Not blocked: a wait returns at once and counts nothing.
    listener.wait(std::stop_token{});
    EXPECT_EQ(manager.blockedTimes().front().blockedWaits, 0);

    auto voter = manager.newExternalVoter();
    voter.applyBackpressureToAll();
    std::jthread waiting([&listener](const std::stop_token& stopToken) { listener.wait(stopToken); });
    std::this_thread::sleep_for(100ms);

    const auto during = manager.blockedTimes().front();
    EXPECT_EQ(during.source, source);
    EXPECT_EQ(during.blockedWaits, 1);
    EXPECT_GE(during.blockedNanos, 50'000'000);

    voter.releaseBackpressureToAll();
    waiting.join();
    const auto after = manager.blockedTimes().front();
    EXPECT_EQ(after.blockedWaits, 1);
    EXPECT_GE(after.blockedNanos, during.blockedNanos);
    EXPECT_EQ((after - during).blockedWaits, 0);
}

TEST_F(RuntimeStatisticsTest, ActiveSettingStartsNewEpochs)
{
    InferenceOperatorStatistics statistics(OperatorId(1), {.model = "", .batchSize = 8, .execution = "", .confidence = std::nullopt});
    statistics.setup(1);
    const auto initial = statistics.snapshot();
    EXPECT_EQ(initial.activeBatchSize, 8);
    EXPECT_FALSE(initial.activeInt8);
    EXPECT_EQ(initial.epoch, 0);

    statistics.setActiveSetting(2, true);
    const auto switched = statistics.snapshot();
    EXPECT_EQ(switched.activeBatchSize, 2);
    EXPECT_TRUE(switched.activeInt8);
    EXPECT_EQ(switched.epoch, 1);
    /// A window keeps the setting of its latest snapshot.
    EXPECT_EQ((switched - initial).epoch, 1);
    EXPECT_EQ((switched - initial).activeBatchSize, 2);
}

namespace
{
InferenceOperatorSignals
operatorSignals(const InferenceSetting active, const std::optional<double> meanBatch, const std::optional<double> confidence)
{
    return InferenceOperatorSignals{
        .queryId = QueryId(1),
        .operatorId = OperatorId(2),
        .active = active,
        .candidateBatchSizes = {1, 2, 4, 8},
        .hasInt8Variant = true,
        .maxConfidenceDrop = 0.05,
        .switching = false,
        .meanBatch = meanBatch,
        .meanConfidence = confidence,
        .modelBusyCores = 1.0};
}

WorkerSignals load(const double utilization)
{
    return WorkerSignals{.utilization = utilization, .maxBlockedFraction = 0};
}
}

TEST_F(RuntimeStatisticsTest, PolicyEscalatesFreeLeversFirstWithHysteresis)
{
    AdaptivePolicyConfiguration configuration;
    configuration.overloadEvaluations = 2;
    configuration.cooldown = 5000ms;
    AdaptivePolicy policy(configuration);
    auto now = std::chrono::steady_clock::now();

    /// One overloaded evaluation is not enough.
    EXPECT_TRUE(policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 2, .int8 = false}, 2.0, 0.9)}).empty());
    /// The second one grows the batch size, as the batches fill.
    now += 500ms;
    const auto grow = policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 2, .int8 = false}, 2.0, 0.9)});
    ASSERT_EQ(grow.size(), 1);
    EXPECT_EQ(grow.front().to, (InferenceSetting{.batchSize = 4, .int8 = false}));

    /// Within the cooldown, nothing happens.
    now += 500ms;
    EXPECT_TRUE(policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 4, .int8 = false}, 1.5, 0.9)}).empty());

    /// After it, batches that do not fill leave int8 as the only lever.
    now += 5000ms;
    const auto int8 = policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 4, .int8 = false}, 1.5, 0.9)});
    ASSERT_EQ(int8.size(), 1);
    EXPECT_EQ(int8.front().to, (InferenceSetting{.batchSize = 4, .int8 = true}));
    EXPECT_NEAR(policy.getBaseline(QueryId(1), OperatorId(2)).value(), 0.9, 1e-9);
}

TEST_F(RuntimeStatisticsTest, PolicyNeedsABaselineForInt8)
{
    AdaptivePolicyConfiguration configuration;
    configuration.overloadEvaluations = 1;
    AdaptivePolicy policy(configuration);
    const auto now = std::chrono::steady_clock::now();
    /// No confidences yet and batches that do not fill: there is nothing the policy may do.
    EXPECT_TRUE(policy.evaluate(now, load(0.99), {operatorSignals({.batchSize = 8, .int8 = false}, 1.0, std::nullopt)}).empty());
    /// Backpressure is overload as well.
    const auto decisions = policy.evaluate(
        now + 10s,
        WorkerSignals{.utilization = 0.3, .maxBlockedFraction = 0.2},
        {operatorSignals({.batchSize = 8, .int8 = false}, 1.0, 0.8)});
    ASSERT_EQ(decisions.size(), 1);
    EXPECT_TRUE(decisions.front().to.int8);
}

TEST_F(RuntimeStatisticsTest, PolicyGuardRevertsInt8AndBlocksIt)
{
    AdaptivePolicyConfiguration configuration;
    configuration.overloadEvaluations = 1;
    configuration.int8BlockAfterGuard = 30000ms;
    AdaptivePolicy policy(configuration);
    auto now = std::chrono::steady_clock::now();
    /// Learn the baseline 0.9 under the declared model.
    EXPECT_FALSE(policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 8, .int8 = false}, 1.0, 0.9)}).empty());

    /// Within the allowed drop, int8 stays, even under overload.
    now += 10s;
    EXPECT_TRUE(policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 8, .int8 = true}, 1.0, 0.86)}).empty());
    /// Beyond it, the guard switches back at once, whatever the load.
    now += 1s;
    const auto guard = policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 8, .int8 = true}, 1.0, 0.8)});
    ASSERT_EQ(guard.size(), 1);
    EXPECT_FALSE(guard.front().to.int8);

    /// Int8 stays off while it is blocked, though the load still asks for it.
    now += 10s;
    EXPECT_TRUE(policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 8, .int8 = false}, 1.0, 0.9)}).empty());
    now += 30s;
    const auto again = policy.evaluate(now, load(0.95), {operatorSignals({.batchSize = 8, .int8 = false}, 1.0, 0.9)});
    ASSERT_EQ(again.size(), 1);
    EXPECT_TRUE(again.front().to.int8);
}

TEST_F(RuntimeStatisticsTest, PolicyRelaxesAccuracyFirstThenShrinks)
{
    AdaptivePolicyConfiguration configuration;
    configuration.underloadEvaluations = 3;
    configuration.cooldown = 0ms;
    AdaptivePolicy policy(configuration);
    auto now = std::chrono::steady_clock::now();
    /// Learn a baseline, so the int8 confidence below passes the guard.
    EXPECT_TRUE(policy.evaluate(now, load(0.7), {operatorSignals({.batchSize = 8, .int8 = false}, 3.0, 0.9)}).empty());

    std::vector<AdaptiveDecision> decisions;
    for (int evaluation = 0; evaluation < 3; ++evaluation)
    {
        now += 500ms;
        decisions = policy.evaluate(now, load(0.2), {operatorSignals({.batchSize = 8, .int8 = true}, 3.0, 0.9)});
    }
    ASSERT_EQ(decisions.size(), 1);
    EXPECT_EQ(decisions.front().to, (InferenceSetting{.batchSize = 8, .int8 = false}));

    for (int evaluation = 0; evaluation < 3; ++evaluation)
    {
        now += 500ms;
        decisions = policy.evaluate(now, load(0.2), {operatorSignals({.batchSize = 8, .int8 = false}, 3.0, 0.9)});
    }
    ASSERT_EQ(decisions.size(), 1);
    /// The smallest batch size that holds the mean batch of 3.
    EXPECT_EQ(decisions.front().to, (InferenceSetting{.batchSize = 4, .int8 = false}));
}

TEST_F(RuntimeStatisticsTest, PolicyWaitsForASwitchInProgress)
{
    AdaptivePolicyConfiguration configuration;
    configuration.overloadEvaluations = 1;
    AdaptivePolicy policy(configuration);
    auto signals = operatorSignals({.batchSize = 2, .int8 = false}, 2.0, 0.9);
    signals.switching = true;
    EXPECT_TRUE(policy.evaluate(std::chrono::steady_clock::now(), load(0.99), {signals}).empty());
}

}
