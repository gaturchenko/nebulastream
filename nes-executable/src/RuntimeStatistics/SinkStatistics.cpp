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

#include <RuntimeStatistics/SinkStatistics.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <Identifiers/Identifiers.hpp>
#include <Time/Timestamp.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

namespace
{
/// Latencies below this are exact, each power of two above it is split into this many buckets.
constexpr uint64_t SubBuckets = 8;
constexpr uint64_t SubBucketBits = 3;
}

size_t latencyBucket(const uint64_t millis)
{
    if (millis < SubBuckets)
    {
        return millis;
    }
    const auto exponent = static_cast<uint64_t>(std::bit_width(millis)) - 1; /// >= SubBucketBits
    const auto subBucket = (millis >> (exponent - SubBucketBits)) & (SubBuckets - 1);
    const auto bucket = SubBuckets + ((exponent - SubBucketBits) * SubBuckets) + subBucket;
    return std::min<size_t>(bucket, LatencySnapshot::NumberOfBuckets - 1);
}

uint64_t latencyBucketLowerBound(const size_t bucket)
{
    if (bucket < SubBuckets)
    {
        return bucket;
    }
    const auto exponent = ((bucket - SubBuckets) / SubBuckets) + SubBucketBits;
    const auto subBucket = (bucket - SubBuckets) % SubBuckets;
    return (SubBuckets + subBucket) << (exponent - SubBucketBits);
}

LatencySnapshot LatencySnapshot::operator-(const LatencySnapshot& earlier) const
{
    LatencySnapshot delta;
    delta.buffers = buffers - earlier.buffers;
    delta.tuples = tuples - earlier.tuples;
    delta.unstampedBuffers = unstampedBuffers - earlier.unstampedBuffers;
    delta.latencyMillisTimesTuples = latencyMillisTimesTuples - earlier.latencyMillisTimesTuples;
    for (size_t bucket = 0; bucket < NumberOfBuckets; ++bucket)
    {
        delta.tuplesPerBucket.at(bucket) = tuplesPerBucket.at(bucket) - earlier.tuplesPerBucket.at(bucket);
    }
    delta.watermark = watermark > earlier.watermark ? watermark - earlier.watermark : 0;
    return delta;
}

double LatencySnapshot::quantileMillis(const double quantile) const
{
    uint64_t total = 0;
    for (const auto count : tuplesPerBucket)
    {
        total += count;
    }
    if (total == 0)
    {
        return 0.0;
    }
    const auto rank = std::clamp(quantile, 0.0, 1.0) * static_cast<double>(total);
    uint64_t below = 0;
    for (size_t bucket = 0; bucket < NumberOfBuckets; ++bucket)
    {
        const auto count = tuplesPerBucket.at(bucket);
        if (count > 0 && static_cast<double>(below + count) >= rank)
        {
            const auto lower = static_cast<double>(latencyBucketLowerBound(bucket));
            /// Exact buckets hold a single millisecond value, and the open last bucket has no upper bound to interpolate to.
            if (bucket < SubBuckets || bucket == NumberOfBuckets - 1)
            {
                return lower;
            }
            const auto upper = static_cast<double>(latencyBucketLowerBound(bucket + 1));
            const auto fraction = (rank - static_cast<double>(below)) / static_cast<double>(count);
            return lower + (fraction * (upper - lower));
        }
        below += count;
    }
    return static_cast<double>(latencyBucketLowerBound(NumberOfBuckets - 1));
}

double LatencySnapshot::meanMillis() const
{
    return tuples == 0 ? 0.0 : static_cast<double>(latencyMillisTimesTuples) / static_cast<double>(tuples);
}

SinkStatistics::SinkStatistics(const PipelineId pipelineId) : pipelineId(pipelineId)
{
}

void SinkStatistics::setup(const size_t numberOfWorkerThreads)
{
    PRECONDITION(numberOfWorkerThreads > 0, "sink statistics need at least one worker thread");
    std::call_once(
        setupOnce,
        [this, numberOfWorkerThreads]
        {
            slots = std::make_unique<Slot[]>(numberOfWorkerThreads);
            numberOfSlots = numberOfWorkerThreads;
        });
}

void SinkStatistics::recordBuffer(const WorkerThreadId worker, const uint64_t tuples, const uint64_t latencyMillis)
{
    PRECONDITION(numberOfSlots > 0, "sink statistics were not set up");
    auto& slot = slots[worker.getRawValue() % numberOfSlots];
    slot.buffers.fetch_add(1, std::memory_order_relaxed);
    slot.tuples.fetch_add(tuples, std::memory_order_relaxed);
    slot.latencyMillisTimesTuples.fetch_add(latencyMillis * tuples, std::memory_order_relaxed);
    slot.tuplesPerBucket.at(latencyBucket(latencyMillis)).fetch_add(tuples, std::memory_order_relaxed);
}

void SinkStatistics::recordUnstampedBuffer(const WorkerThreadId worker)
{
    PRECONDITION(numberOfSlots > 0, "sink statistics were not set up");
    slots[worker.getRawValue() % numberOfSlots].unstampedBuffers.fetch_add(1, std::memory_order_relaxed);
}

void SinkStatistics::recordWatermark(const WorkerThreadId worker, const uint64_t watermark)
{
    PRECONDITION(numberOfSlots > 0, "sink statistics were not set up");
    /// The last buffers of a query may carry the invalid or the infinite watermark, which are no progress of event time.
    if (watermark == Timestamp::INVALID_VALUE || watermark == Timestamp::INFINITE_VALUE)
    {
        return;
    }
    auto& slot = slots[worker.getRawValue() % numberOfSlots];
    if (watermark > slot.watermark.load(std::memory_order_relaxed))
    {
        slot.watermark.store(watermark, std::memory_order_relaxed);
    }
}

LatencySnapshot SinkStatistics::snapshot() const
{
    LatencySnapshot result;
    for (size_t index = 0; index < numberOfSlots; ++index)
    {
        const auto& slot = slots[index];
        result.buffers += slot.buffers.load(std::memory_order_relaxed);
        result.tuples += slot.tuples.load(std::memory_order_relaxed);
        result.unstampedBuffers += slot.unstampedBuffers.load(std::memory_order_relaxed);
        result.latencyMillisTimesTuples += slot.latencyMillisTimesTuples.load(std::memory_order_relaxed);
        for (size_t bucket = 0; bucket < LatencySnapshot::NumberOfBuckets; ++bucket)
        {
            result.tuplesPerBucket.at(bucket) += slot.tuplesPerBucket.at(bucket).load(std::memory_order_relaxed);
        }
        result.watermark = std::max(result.watermark, slot.watermark.load(std::memory_order_relaxed));
    }
    return result;
}

}
