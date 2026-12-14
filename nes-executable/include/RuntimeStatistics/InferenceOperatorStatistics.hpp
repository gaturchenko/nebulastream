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
#include <string>
#include <Identifiers/Identifiers.hpp>

namespace NES
{

/// The configuration an inference operator runs with.
struct InferenceOperatorConfiguration
{
    /// The registered model, which also identifies its variant, e.g., a quantized model.
    std::string model;
    /// The batch size the operator was compiled with, 1 for unbatched inference.
    uint64_t batchSize = 1;
    /// The execution mode and precision of the compiled model, e.g., "ACCURACY/DEFAULT".
    std::string execution;

    bool operator==(const InferenceOperatorConfiguration&) const = default;
};

/// The cumulative counters of an inference operator at one point in time.
struct InferenceOperatorSnapshot
{
    /// Model calls are bucketed by their effective batch size n, the number of records they infer (see `batchBucket`).
    static constexpr size_t NumberOfBatchBuckets = 8;

    uint64_t calls = 0;
    uint64_t records = 0;
    uint64_t modelNanos = 0;
    std::array<uint64_t, NumberOfBatchBuckets> callsPerBucket{};
    std::array<uint64_t, NumberOfBatchBuckets> modelNanosPerBucket{};

    /// The events that make a window over these snapshots meaningful.
    [[nodiscard]] uint64_t events() const { return calls; }

    /// The counters of the interval between `earlier` and this snapshot.
    [[nodiscard]] InferenceOperatorSnapshot operator-(const InferenceOperatorSnapshot& earlier) const;
};

/// The bucket of a model call over `records` records, the last bucket holds every larger call.
[[nodiscard]] size_t batchBucket(uint64_t records);

/// The smallest effective batch size of `bucket`.
[[nodiscard]] uint64_t batchBucketLowerBound(size_t bucket);

/// Counts the model calls of one inference operator.
/// Each worker thread counts into its own cache line, which the sampler reads while the workers run.
class InferenceOperatorStatistics
{
public:
    InferenceOperatorStatistics(OperatorId operatorId, InferenceOperatorConfiguration configuration);

    /// Prepares the counters of `numberOfWorkerThreads` workers, for the operator in pipeline `pipelineId`.
    void setup(size_t numberOfWorkerThreads, PipelineId pipelineId);

    /// Counts one model call of `worker` over `records` records, padding excluded, that took `modelTime`.
    void recordCall(WorkerThreadId worker, uint64_t records, std::chrono::nanoseconds modelTime);

    /// The sum of the counters of all workers. May be called while the workers record calls.
    [[nodiscard]] InferenceOperatorSnapshot snapshot() const;

    [[nodiscard]] OperatorId getOperatorId() const { return operatorId; }

    /// The pipeline whose tasks call the model, INVALID before `setup`.
    [[nodiscard]] PipelineId getPipelineId() const { return pipelineId; }

    [[nodiscard]] const InferenceOperatorConfiguration& getConfiguration() const { return configuration; }

private:
    struct alignas(64) Slot
    {
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> records{0};
        std::atomic<uint64_t> modelNanos{0};
        std::array<std::atomic<uint64_t>, InferenceOperatorSnapshot::NumberOfBatchBuckets> callsPerBucket{};
        std::array<std::atomic<uint64_t>, InferenceOperatorSnapshot::NumberOfBatchBuckets> modelNanosPerBucket{};
    };

    OperatorId operatorId;
    InferenceOperatorConfiguration configuration;
    PipelineId pipelineId = INVALID<PipelineId>;
    std::once_flag setupOnce;
    /// Indexed by worker thread id modulo their number.
    /// Two workers that share a slot only contend on it, as every counter is incremented atomically.
    std::unique_ptr<Slot[]> slots;
    size_t numberOfSlots = 0;
};

}
