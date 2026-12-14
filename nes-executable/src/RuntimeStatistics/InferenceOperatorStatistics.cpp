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

#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <Identifiers/Identifiers.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

InferenceOperatorSnapshot InferenceOperatorSnapshot::operator-(const InferenceOperatorSnapshot& earlier) const
{
    InferenceOperatorSnapshot delta;
    delta.calls = calls - earlier.calls;
    delta.records = records - earlier.records;
    delta.modelNanos = modelNanos - earlier.modelNanos;
    for (size_t bucket = 0; bucket < NumberOfBatchBuckets; ++bucket)
    {
        delta.callsPerBucket.at(bucket) = callsPerBucket.at(bucket) - earlier.callsPerBucket.at(bucket);
        delta.modelNanosPerBucket.at(bucket) = modelNanosPerBucket.at(bucket) - earlier.modelNanosPerBucket.at(bucket);
    }
    return delta;
}

size_t batchBucket(const uint64_t records)
{
    if (records <= 1)
    {
        return 0;
    }
    /// 2 -> 1, 3-4 -> 2, 5-8 -> 3, ...
    return std::min<size_t>(std::bit_width(records - 1), InferenceOperatorSnapshot::NumberOfBatchBuckets - 1);
}

uint64_t batchBucketLowerBound(const size_t bucket)
{
    return bucket == 0 ? 1 : (uint64_t{1} << (bucket - 1)) + 1;
}

InferenceOperatorStatistics::InferenceOperatorStatistics(const OperatorId operatorId, InferenceOperatorConfiguration configuration)
    : operatorId(operatorId), configuration(std::move(configuration))
{
}

void InferenceOperatorStatistics::setup(const size_t numberOfWorkerThreads, const PipelineId pipelineId)
{
    PRECONDITION(numberOfWorkerThreads > 0, "inference operator statistics need at least one worker thread");
    std::call_once(
        setupOnce,
        [this, numberOfWorkerThreads, pipelineId]
        {
            this->pipelineId = pipelineId;
            slots = std::make_unique<Slot[]>(numberOfWorkerThreads);
            numberOfSlots = numberOfWorkerThreads;
        });
}

void InferenceOperatorStatistics::recordCall(const WorkerThreadId worker, const uint64_t records, const std::chrono::nanoseconds modelTime)
{
    PRECONDITION(numberOfSlots > 0, "inference operator statistics were not set up");
    auto& slot = slots[worker.getRawValue() % numberOfSlots];
    const auto nanos = static_cast<uint64_t>(std::max<std::chrono::nanoseconds::rep>(modelTime.count(), 0));
    const auto bucket = batchBucket(records);
    slot.calls.fetch_add(1, std::memory_order_relaxed);
    slot.records.fetch_add(records, std::memory_order_relaxed);
    slot.modelNanos.fetch_add(nanos, std::memory_order_relaxed);
    slot.callsPerBucket.at(bucket).fetch_add(1, std::memory_order_relaxed);
    slot.modelNanosPerBucket.at(bucket).fetch_add(nanos, std::memory_order_relaxed);
}

InferenceOperatorSnapshot InferenceOperatorStatistics::snapshot() const
{
    /// The counters are read one by one, so a snapshot may count a call in some counters but not yet in others.
    /// That skews one interval by at most one call per worker and is corrected by the next.
    InferenceOperatorSnapshot result;
    for (size_t index = 0; index < numberOfSlots; ++index)
    {
        const auto& slot = slots[index];
        result.calls += slot.calls.load(std::memory_order_relaxed);
        result.records += slot.records.load(std::memory_order_relaxed);
        result.modelNanos += slot.modelNanos.load(std::memory_order_relaxed);
        for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfBatchBuckets; ++bucket)
        {
            result.callsPerBucket.at(bucket) += slot.callsPerBucket.at(bucket).load(std::memory_order_relaxed);
            result.modelNanosPerBucket.at(bucket) += slot.modelNanosPerBucket.at(bucket).load(std::memory_order_relaxed);
        }
    }
    return result;
}

}
