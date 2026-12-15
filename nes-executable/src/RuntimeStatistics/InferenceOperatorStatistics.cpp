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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
    delta.confidences = confidences - earlier.confidences;
    delta.confidenceMicros = confidenceMicros - earlier.confidenceMicros;
    for (size_t bucket = 0; bucket < NumberOfConfidenceBuckets; ++bucket)
    {
        delta.confidencesPerBucket.at(bucket) = confidencesPerBucket.at(bucket) - earlier.confidencesPerBucket.at(bucket);
    }
    delta.invalidConfidences = invalidConfidences - earlier.invalidConfidences;
    delta.gatheredBatches = gatheredBatches - earlier.gatheredBatches;
    delta.partialBatches = partialBatches - earlier.partialBatches;
    delta.gatherNanos = gatherNanos - earlier.gatherNanos;
    delta.activeBatchSize = activeBatchSize;
    delta.activeInt8 = activeInt8;
    delta.epoch = epoch;
    return delta;
}

double InferenceOperatorSnapshot::meanConfidence() const
{
    return confidences == 0 ? 0.0 : static_cast<double>(confidenceMicros) / 1e6 / static_cast<double>(confidences);
}

double InferenceOperatorSnapshot::confidenceQuantile(const double quantile) const
{
    if (confidences == 0)
    {
        return 0.0;
    }
    constexpr auto width = 1.0 / NumberOfConfidenceBuckets;
    const auto target = std::clamp(quantile, 0.0, 1.0) * static_cast<double>(confidences);
    double below = 0;
    for (size_t bucket = 0; bucket < NumberOfConfidenceBuckets; ++bucket)
    {
        const auto inBucket = static_cast<double>(confidencesPerBucket.at(bucket));
        if (inBucket > 0 && below + inBucket >= target)
        {
            return (static_cast<double>(bucket) + (target - below) / inBucket) * width;
        }
        below += inBucket;
    }
    return 1.0;
}

double InferenceOperatorSnapshot::fractionBelow(const double threshold) const
{
    if (confidences == 0)
    {
        return 0.0;
    }
    const auto buckets = std::min(
        static_cast<size_t>(std::max(threshold, 0.0) * static_cast<double>(NumberOfConfidenceBuckets)), NumberOfConfidenceBuckets);
    uint64_t below = 0;
    for (size_t bucket = 0; bucket < buckets; ++bucket)
    {
        below += confidencesPerBucket.at(bucket);
    }
    return static_cast<double>(below) / static_cast<double>(confidences);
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

size_t confidenceBucket(const float confidence)
{
    /// A confidence of exactly 1 belongs to the last bucket.
    return std::min(
        static_cast<size_t>(confidence * static_cast<float>(InferenceOperatorSnapshot::NumberOfConfidenceBuckets)),
        InferenceOperatorSnapshot::NumberOfConfidenceBuckets - 1);
}

InferenceOperatorStatistics::InferenceOperatorStatistics(const OperatorId operatorId, InferenceOperatorConfiguration configuration)
    : operatorId(operatorId), configuration(std::move(configuration)), activeSetting(this->configuration.batchSize & 0x7FFF'FFFFULL)
{
}

void InferenceOperatorStatistics::setActiveSetting(const uint64_t batchSize, const bool int8)
{
    const auto epoch = (activeSetting.load(std::memory_order_relaxed) >> 32U) + 1;
    activeSetting.store((epoch << 32U) | (int8 ? 0x8000'0000ULL : 0) | (batchSize & 0x7FFF'FFFFULL), std::memory_order_relaxed);
}

void InferenceOperatorStatistics::setup(const size_t numberOfWorkerThreads)
{
    PRECONDITION(numberOfWorkerThreads > 0, "inference operator statistics need at least one worker thread");
    std::call_once(
        setupOnce,
        [this, numberOfWorkerThreads]
        {
            slots = std::make_unique<Slot[]>(numberOfWorkerThreads);
            numberOfSlots = numberOfWorkerThreads;
        });
}

void InferenceOperatorStatistics::setPipelineId(const PipelineId pipelineId)
{
    this->pipelineId.store(pipelineId.getRawValue(), std::memory_order_relaxed);
}

InferenceOperatorStatistics::Slot& InferenceOperatorStatistics::slotOf(const WorkerThreadId worker) const
{
    PRECONDITION(numberOfSlots > 0, "inference operator statistics were not set up");
    return slots[worker.getRawValue() % numberOfSlots];
}

void InferenceOperatorStatistics::recordCall(const WorkerThreadId worker, const uint64_t records, const std::chrono::nanoseconds modelTime)
{
    auto& slot = slotOf(worker);
    const auto nanos = static_cast<uint64_t>(std::max<std::chrono::nanoseconds::rep>(modelTime.count(), 0));
    const auto bucket = batchBucket(records);
    slot.calls.fetch_add(1, std::memory_order_relaxed);
    slot.records.fetch_add(records, std::memory_order_relaxed);
    slot.modelNanos.fetch_add(nanos, std::memory_order_relaxed);
    slot.callsPerBucket.at(bucket).fetch_add(1, std::memory_order_relaxed);
    slot.modelNanosPerBucket.at(bucket).fetch_add(nanos, std::memory_order_relaxed);
}

void InferenceOperatorStatistics::recordConfidences(const WorkerThreadId worker, const int8_t* outputTensor, const uint64_t records)
{
    if (!configuration.confidence.has_value() || outputTensor == nullptr)
    {
        return;
    }
    const auto& [field, offset, stride] = *configuration.confidence;
    auto& slot = slotOf(worker);
    uint64_t valid = 0;
    uint64_t invalid = 0;
    uint64_t micros = 0;
    std::array<uint64_t, InferenceOperatorSnapshot::NumberOfConfidenceBuckets> perBucket{};
    for (uint64_t record = 0; record < records; ++record)
    {
        float confidence = 0;
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) the slots of a tensor lie `stride` bytes apart
        std::memcpy(&confidence, outputTensor + (record * stride) + offset, sizeof(confidence));
        if (!(confidence >= 0.0F && confidence <= 1.0F))
        {
            ++invalid;
            continue;
        }
        ++valid;
        micros += static_cast<uint64_t>(std::lround(static_cast<double>(confidence) * 1e6));
        ++perBucket.at(confidenceBucket(confidence));
    }
    slot.confidences.fetch_add(valid, std::memory_order_relaxed);
    slot.confidenceMicros.fetch_add(micros, std::memory_order_relaxed);
    slot.invalidConfidences.fetch_add(invalid, std::memory_order_relaxed);
    for (size_t bucket = 0; bucket < perBucket.size(); ++bucket)
    {
        if (perBucket.at(bucket) > 0)
        {
            slot.confidencesPerBucket.at(bucket).fetch_add(perBucket.at(bucket), std::memory_order_relaxed);
        }
    }
}

void InferenceOperatorStatistics::recordGatheredBatch(
    const WorkerThreadId worker, const bool full, const std::chrono::nanoseconds gatherTime)
{
    auto& slot = slotOf(worker);
    slot.gatheredBatches.fetch_add(1, std::memory_order_relaxed);
    if (!full)
    {
        slot.partialBatches.fetch_add(1, std::memory_order_relaxed);
    }
    slot.gatherNanos.fetch_add(
        static_cast<uint64_t>(std::max<std::chrono::nanoseconds::rep>(gatherTime.count(), 0)), std::memory_order_relaxed);
}

InferenceOperatorSnapshot InferenceOperatorStatistics::snapshot() const
{
    /// The counters are read one by one, so a snapshot may count a call in some counters but not yet in others.
    /// That skews one interval by at most one call per worker and is corrected by the next.
    InferenceOperatorSnapshot result;
    const auto setting = activeSetting.load(std::memory_order_relaxed);
    result.activeBatchSize = setting & 0x7FFF'FFFFULL;
    result.activeInt8 = (setting & 0x8000'0000ULL) != 0;
    result.epoch = setting >> 32U;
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
        result.confidences += slot.confidences.load(std::memory_order_relaxed);
        result.confidenceMicros += slot.confidenceMicros.load(std::memory_order_relaxed);
        for (size_t bucket = 0; bucket < InferenceOperatorSnapshot::NumberOfConfidenceBuckets; ++bucket)
        {
            result.confidencesPerBucket.at(bucket) += slot.confidencesPerBucket.at(bucket).load(std::memory_order_relaxed);
        }
        result.invalidConfidences += slot.invalidConfidences.load(std::memory_order_relaxed);
        result.gatheredBatches += slot.gatheredBatches.load(std::memory_order_relaxed);
        result.partialBatches += slot.partialBatches.load(std::memory_order_relaxed);
        result.gatherNanos += slot.gatherNanos.load(std::memory_order_relaxed);
    }
    return result;
}

}
