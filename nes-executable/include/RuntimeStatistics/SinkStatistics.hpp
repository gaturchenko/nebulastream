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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// The cumulative latency histogram of a sink at one point in time, weighted by tuples.
/// The latency of a buffer is the ingestion time of its oldest record in the pipelines that propagate it,
/// to the moment the sink receives it. Every tuple of the buffer counts with it.
struct LatencySnapshot
{
    /// Log-linear buckets in milliseconds: 0-7 ms are exact, every power of two above is split into 8 buckets of equal
    /// width, i.e., at most 12.5% of their lower bound. The last bucket holds everything from about 131 s on.
    static constexpr size_t NumberOfBuckets = 8 + (14 * 8);

    uint64_t buffers = 0;
    uint64_t tuples = 0;
    /// Buffers without a creation timestamp, e.g., from sources that set the metadata of their buffers themselves.
    /// Their latency is unknown, so they count in no other field.
    uint64_t unstampedBuffers = 0;
    /// The sum of latency times tuples, for the mean.
    uint64_t latencyMillisTimesTuples = 0;
    std::array<uint64_t, NumberOfBuckets> tuplesPerBucket{};
    /// The largest watermark the sink received, in the milliseconds of event time, zero before the first watermark.
    /// In terms of a difference of two snapshots, it shows how far the watermark advanced.
    uint64_t watermark = 0;

    [[nodiscard]] uint64_t events() const { return tuples; }

    [[nodiscard]] LatencySnapshot operator-(const LatencySnapshot& earlier) const;

    /// The latency below which a fraction `quantile` of the tuples lie, interpolated linearly within its bucket.
    /// Zero without tuples.
    [[nodiscard]] double quantileMillis(double quantile) const;

    [[nodiscard]] double meanMillis() const;
};

/// The bucket of a latency of `millis` milliseconds.
[[nodiscard]] size_t latencyBucket(uint64_t millis);

/// The smallest latency of `bucket` in milliseconds.
[[nodiscard]] uint64_t latencyBucketLowerBound(size_t bucket);

/// Records the latency of the buffers a sink receives.
class SinkStatistics
{
public:
    explicit SinkStatistics(PipelineId pipelineId);

    /// Prepares the histograms of `numberOfWorkerThreads` workers, see `InferenceOperatorStatistics::setup`.
    void setup(size_t numberOfWorkerThreads);

    /// Counts a buffer of `tuples` tuples that `worker` handed to the sink `latencyMillis` after its creation timestamp.
    void recordBuffer(WorkerThreadId worker, uint64_t tuples, uint64_t latencyMillis);

    /// Counts a buffer that carries no creation timestamp.
    void recordUnstampedBuffer(WorkerThreadId worker);

    /// Notes the watermark of a buffer `worker` handed to the sink, of every buffer, also of an empty one.
    void recordWatermark(WorkerThreadId worker, uint64_t watermark);

    [[nodiscard]] LatencySnapshot snapshot() const;

    [[nodiscard]] PipelineId getPipelineId() const { return pipelineId; }

private:
    struct alignas(64) Slot
    {
        std::atomic<uint64_t> buffers{0};
        std::atomic<uint64_t> tuples{0};
        std::atomic<uint64_t> unstampedBuffers{0};
        std::atomic<uint64_t> latencyMillisTimesTuples{0};
        std::array<std::atomic<uint64_t>, LatencySnapshot::NumberOfBuckets> tuplesPerBucket{};
        /// The largest watermark of the slot. Only workers that share the slot race on it, which at worst loses an
        /// advance until their next buffer.
        std::atomic<uint64_t> watermark{0};
    };

    PipelineId pipelineId;
    std::once_flag setupOnce;
    std::unique_ptr<Slot[]> slots;
    size_t numberOfSlots = 0;
};

}
