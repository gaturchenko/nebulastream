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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// Where the confidence of a record lies in the output tensor of a model: a FLOAT32 at `offset` bytes into the record's
/// output slot of `stride` bytes.
struct ConfidenceLocation
{
    std::string field;
    size_t offset = 0;
    size_t stride = 0;

    bool operator==(const ConfidenceLocation&) const = default;
};

/// The configuration an inference operator runs with.
struct InferenceOperatorConfiguration
{
    /// The registered model, which also identifies its variant, e.g., a quantized model.
    std::string model;
    /// The batch size the operator was compiled with, 1 for unbatched inference.
    uint64_t batchSize = 1;
    /// The execution mode and precision of the compiled model, e.g., "ACCURACY/DEFAULT".
    std::string execution;
    /// Set if the model declares a confidence field (CREATE MODEL ... SET ('field' AS INFERENCE.CONFIDENCE)).
    std::optional<ConfidenceLocation> confidence;

    bool operator==(const InferenceOperatorConfiguration&) const = default;
};

/// The cumulative counters of an inference operator at one point in time.
struct InferenceOperatorSnapshot
{
    /// Model calls are bucketed by their effective batch size n, the number of records they infer (see `batchBucket`).
    static constexpr size_t NumberOfBatchBuckets = 8;
    /// Confidences in [0, 1] are bucketed in steps of 1/20.
    static constexpr size_t NumberOfConfidenceBuckets = 20;

    uint64_t calls = 0;
    uint64_t records = 0;
    uint64_t modelNanos = 0;
    std::array<uint64_t, NumberOfBatchBuckets> callsPerBucket{};
    std::array<uint64_t, NumberOfBatchBuckets> modelNanosPerBucket{};

    /// The confidences of the records in [0, 1], if the model declares a confidence field.
    uint64_t confidences = 0;
    /// The sum of the confidences in millionths, for the mean.
    uint64_t confidenceMicros = 0;
    std::array<uint64_t, NumberOfConfidenceBuckets> confidencesPerBucket{};
    /// Confidences outside of [0, 1] or NaN, e.g., of a model whose confidence field holds a logit. They count nowhere else.
    uint64_t invalidConfidences = 0;

    /// Batches that cross-buffer batching gathered, from the start of a batch to its emission.
    uint64_t gatheredBatches = 0;
    /// Gathered batches that were emitted before they were full, at the end of the input.
    uint64_t partialBatches = 0;
    uint64_t gatherNanos = 0;

    /// The setting the operator currently runs with taken from the window's latest snapshot.
    /// The epoch counts the switches, so a window that spans a switch can be recognized.
    uint64_t activeBatchSize = 0;
    bool activeInt8 = false;
    uint64_t epoch = 0;

    /// The events that make a window over these snapshots meaningful.
    [[nodiscard]] uint64_t events() const { return calls; }

    /// The counters of the interval between `earlier` and this snapshot.
    [[nodiscard]] InferenceOperatorSnapshot operator-(const InferenceOperatorSnapshot& earlier) const;

    /// The mean confidence, zero without confidences.
    [[nodiscard]] double meanConfidence() const;

    /// The confidence below which a fraction `quantile` of the records lie, interpolated linearly within its bucket.
    /// Zero without confidences.
    [[nodiscard]] double confidenceQuantile(double quantile) const;

    /// The fraction of the records whose confidence is below `threshold`, which is rounded down to a bucket boundary.
    [[nodiscard]] double fractionBelow(double threshold) const;
};

/// The bucket of a model call over `records` records, the last bucket holds every larger call.
[[nodiscard]] size_t batchBucket(uint64_t records);

/// The smallest effective batch size of `bucket`.
[[nodiscard]] uint64_t batchBucketLowerBound(size_t bucket);

/// The bucket of a confidence in [0, 1].
[[nodiscard]] size_t confidenceBucket(float confidence);

/// Counts the model calls of one inference operator.
/// Each worker thread counts into its own cache line, which the sampler reads while the workers run.
class InferenceOperatorStatistics
{
public:
    InferenceOperatorStatistics(OperatorId operatorId, InferenceOperatorConfiguration configuration);

    /// Prepares the counters of `numberOfWorkerThreads` workers. Only the first call has an effect.
    void setup(size_t numberOfWorkerThreads);

    /// Notes the pipeline whose tasks call the model.
    void setPipelineId(PipelineId pipelineId);

    /// Counts one model call of `worker` over `records` records, padding excluded, that took `modelTime`.
    void recordCall(WorkerThreadId worker, uint64_t records, std::chrono::nanoseconds modelTime);

    /// Counts the confidences of the first `records` records in `outputTensor`, see `ConfidenceLocation`.
    /// Does nothing if the model declares no confidence field.
    void recordConfidences(WorkerThreadId worker, const int8_t* outputTensor, uint64_t records);

    /// Counts a batch that cross-buffer batching gathered for `gatherTime`, `full` if it reached its capacity.
    void recordGatheredBatch(WorkerThreadId worker, bool full, std::chrono::nanoseconds gatherTime);

    /// Notes that the operator now runs with batch size `batchSize` and the int8 variant if `int8`, which starts a new epoch.
    void setActiveSetting(uint64_t batchSize, bool int8);

    /// The sum of the counters of all workers. May be called while the workers record calls.
    [[nodiscard]] InferenceOperatorSnapshot snapshot() const;

    [[nodiscard]] OperatorId getOperatorId() const { return operatorId; }

    /// The pipeline whose tasks call the model, INVALID before `setPipelineId`.
    [[nodiscard]] PipelineId getPipelineId() const { return PipelineId(pipelineId.load(std::memory_order_relaxed)); }

    [[nodiscard]] const InferenceOperatorConfiguration& getConfiguration() const { return configuration; }

private:
    struct alignas(64) Slot
    {
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> records{0};
        std::atomic<uint64_t> modelNanos{0};
        std::array<std::atomic<uint64_t>, InferenceOperatorSnapshot::NumberOfBatchBuckets> callsPerBucket{};
        std::array<std::atomic<uint64_t>, InferenceOperatorSnapshot::NumberOfBatchBuckets> modelNanosPerBucket{};
        std::atomic<uint64_t> confidences{0};
        std::atomic<uint64_t> confidenceMicros{0};
        std::array<std::atomic<uint64_t>, InferenceOperatorSnapshot::NumberOfConfidenceBuckets> confidencesPerBucket{};
        std::atomic<uint64_t> invalidConfidences{0};
        std::atomic<uint64_t> gatheredBatches{0};
        std::atomic<uint64_t> partialBatches{0};
        std::atomic<uint64_t> gatherNanos{0};
    };

    [[nodiscard]] Slot& slotOf(WorkerThreadId worker) const;

    OperatorId operatorId;
    InferenceOperatorConfiguration configuration;
    std::atomic<PipelineId::Underlying> pipelineId{INVALID<PipelineId>.getRawValue()};
    /// The active setting packed into one word: the epoch in the upper 32 bits,
    /// the int8 flag in bit 31, and the batch size below.
    std::atomic<uint64_t> activeSetting;
    std::once_flag setupOnce;
    /// Indexed by worker thread id modulo their number.
    /// Two workers that share a slot only contend on it, as every counter is incremented atomically.
    std::unique_ptr<Slot[]> slots;
    size_t numberOfSlots = 0;
};

}
