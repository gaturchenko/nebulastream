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

#include <Inference/BatchInferenceOperatorHandler.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <Identifiers/Identifiers.hpp>
#include <Inference/ThreadLocalRuntimeWrapper.hpp>
#include <Interface/PagedVector/PagedVector.hpp>
#include <Interface/VariableSizedAccess.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <Sequencing/SequenceData.hpp>
#include <Time/Timestamp.hpp>
#include <Util/Logger/Logger.hpp>
#include <Watermark/MultiOriginWatermarkProcessor.hpp>
#include <ErrorHandling.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES
{

BatchInferenceOperatorHandler::Batch::Batch(
    TupleBuffer buffer, const uint64_t tensorOffset, const Timestamp lowerBound, const uint64_t capacity)
    : buffer(std::move(buffer))
    , firstRecord(PagedVector::load(this->buffer).getRecordAddress(this->buffer, 0))
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast,cppcoreguidelines-pro-bounds-pointer-arithmetic) TupleBuffer hands out byte spans
    , firstTensorSlot(reinterpret_cast<int8_t*>(this->buffer.getAvailableMemoryArea<>().data()) + tensorOffset)
    , lowerBound(lowerBound)
    , capacity(capacity)
{
}

uint64_t BatchInferenceOperatorHandler::tensorOffset(const uint64_t batchSize, const uint64_t tupleSize)
{
    constexpr uint64_t cacheLine = 64;
    const auto recordsEnd = PagedVector::getMainBufferSize() + (batchSize * tupleSize);
    return (recordsEnd + cacheLine - 1) / cacheLine * cacheLine;
}

uint64_t BatchInferenceOperatorHandler::Batch::reservedSlots() const
{
    return std::min(claims.load(std::memory_order_acquire), capacity);
}

BatchInferenceOperatorHandler::BatchInferenceOperatorHandler(
    std::vector<OriginId> inputOriginIds,
    const OriginId outputOriginId,
    const uint64_t batchSize,
    const uint64_t tupleSize,
    const uint64_t inputTupleSize,
    std::shared_ptr<InferenceOperatorStatistics> statistics,
    std::shared_ptr<const std::atomic<uint64_t>> activeBatchSize)
    : outputOriginId(outputOriginId)
    , batchSize(batchSize)
    , tupleSize(tupleSize)
    , inputTupleSize(inputTupleSize)
    , statistics(std::move(statistics))
    , activeBatchSize(std::move(activeBatchSize))
    , watermarkProcessor(std::make_unique<MultiOriginWatermarkProcessor>(inputOriginIds))
{
    PRECONDITION(batchSize > 0, "Cross-buffer batching needs a batch size above 0, got {}", batchSize);
    PRECONDITION(!inputOriginIds.empty(), "Cross-buffer batching needs at least one input origin");
}

void BatchInferenceOperatorHandler::setup(const uint64_t numberOfWorkerThreads)
{
    const std::scoped_lock lock(mutex);
    if (workers.size() < numberOfWorkerThreads)
    {
        workers.resize(numberOfWorkerThreads);
    }
    if (statistics != nullptr)
    {
        statistics->setup(numberOfWorkerThreads);
    }
}

BatchInferenceOperatorHandler::WorkerState&
BatchInferenceOperatorHandler::stateOf(const WorkerThreadId worker, const bool requireReservation)
{
    const auto workerIndex = worker.getRawValue();
    INVARIANT(workerIndex < workers.size(), "Worker {} is not one of the {} workers the handler was set up for", worker, workers.size());
    auto& state = workers[workerIndex];
    if (requireReservation)
    {
        INVARIANT(state.reserved, "Worker {} has not reserved a record", worker);
    }
    else
    {
        INVARIANT(!state.reserved, "Worker {} reserved a record before committing its previous one", worker);
    }
    return state;
}

int8_t* BatchInferenceOperatorHandler::reserveRecord(const WorkerThreadId worker, AbstractBufferProvider& bufferProvider)
{
    auto& state = stateOf(worker, false);
    const auto slot = state.batch != nullptr ? state.batch->claims.fetch_add(1, std::memory_order_relaxed) : 0;
    if (state.batch != nullptr && slot < state.batch->capacity)
    {
        state.slot = slot;
        state.reserved = true;
    }
    else
    {
        const std::scoped_lock lock(mutex);
        claimUnderLock(state, bufferProvider);
    }
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) slot < capacity <= batchSize records fit the main buffer
    return state.batch->firstRecord + (state.slot * tupleSize);
}

void BatchInferenceOperatorHandler::claimUnderLock(WorkerState& state, AbstractBufferProvider& bufferProvider)
{
    while (true)
    {
        if (current != nullptr)
        {
            /// Other workers may still claim slots of the current batch without the lock.
            const auto slot = current->claims.fetch_add(1, std::memory_order_relaxed);
            if (slot < current->capacity)
            {
                state.batch = current;
                state.slot = slot;
                state.reserved = true;
                return;
            }
        }
        /// A pooled buffer if the batch fits one and one is free, unpooled otherwise.
        /// Neither allocation waits for a free buffer, so they may run under the lock.
        const auto offset = tensorOffset(batchSize, tupleSize);
        const auto size = offset + (batchSize * inputTupleSize);
        auto buffer = size <= bufferProvider.getBufferSize() ? bufferProvider.getBufferNoBlocking() : std::nullopt;
        if (!buffer.has_value())
        {
            buffer = bufferProvider.getUnpooledBuffer(size);
        }
        if (!buffer.has_value())
        {
            throw CannotAllocateBuffer("No unpooled buffer available for an inference batch of {} records", batchSize);
        }
        detail::initBatchBuffer(buffer.value(), bufferProvider, tupleSize);
        /// The buffer is sized for the largest batch, so the capacity may change from one batch to the next.
        const auto capacity
            = activeBatchSize != nullptr ? std::clamp<uint64_t>(activeBatchSize->load(std::memory_order_relaxed), 1, batchSize) : batchSize;
        current = std::make_shared<Batch>(std::move(buffer.value()), offset, watermarkProcessor->getCurrentWatermark(), capacity);
        openBatches.push_back(current);
    }
}

int8_t* BatchInferenceOperatorHandler::reservedTensorSlot(const WorkerThreadId worker)
{
    const auto& state = stateOf(worker, true);
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) the tensor has batchSize slots
    return state.batch->firstTensorSlot + (state.slot * inputTupleSize);
}

int8_t* BatchInferenceOperatorHandler::allocateVarSized(
    const WorkerThreadId worker, AbstractBufferProvider& bufferProvider, int8_t* fieldSlot, const uint64_t size)
{
    auto& batch = *stateOf(worker, true).batch;
    /// Allocate outside the lock. The unpooled buffer is sized to the value, so a batch does not pin a pooled buffer
    /// per var-sized value.
    auto child = bufferProvider.getUnpooledBuffer(std::max<uint64_t>(size, 1));
    if (!child.has_value())
    {
        throw CannotAllocateBuffer("No unpooled buffer available for a var-sized value of {} bytes in an inference batch", size);
    }
    child->setNumberOfTuples(size);

    const std::scoped_lock lock(batch.childMutex);
    const auto childIndex = batch.buffer.storeChildBuffer(child.value());
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) fieldSlot is the typed VariableSizedAccess slot
    *reinterpret_cast<VariableSizedAccess*>(fieldSlot)
        = VariableSizedAccess{childIndex, VariableSizedAccess::Offset{0}, VariableSizedAccess::Size{size}};
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) TupleBuffer hands out byte spans
    return reinterpret_cast<int8_t*>(batch.buffer.loadChildBuffer(childIndex).getAvailableMemoryArea<>().data());
}

uint64_t BatchInferenceOperatorHandler::storeOverflow(
    const WorkerThreadId worker, AbstractBufferProvider& bufferProvider, const int8_t* content, const uint64_t size)
{
    auto& batch = *stateOf(worker, true).batch;
    /// Allocate and copy outside the lock. The copy is passed with the batch as one of its children.
    auto copy = detail::copyToUnpooledBuffer(bufferProvider, content, size);
    const std::scoped_lock lock(batch.childMutex);
    return batch.buffer.storeChildBuffer(copy).getRawValue();
}

void BatchInferenceOperatorHandler::commitRecord(
    const WorkerThreadId worker, PipelineExecutionContext& pipelineCtx, const Timestamp creationTimestamp)
{
    auto& state = stateOf(worker, true);
    state.reserved = false;
    auto oldest = state.batch->oldestCreation.load(std::memory_order_relaxed);
    while (creationTimestamp.getRawValue() < oldest
           && !state.batch->oldestCreation.compare_exchange_weak(oldest, creationTimestamp.getRawValue(), std::memory_order_relaxed))
    {
    }
    /// Releases the worker's writes to the slot. The commit that completes the batch acquires all of them.
    if (state.batch->committed.fetch_add(1, std::memory_order_acq_rel) + 1 != state.batch->capacity)
    {
        return;
    }
    Emission emission;
    {
        const std::scoped_lock lock(mutex);
        emission = prepareEmission(state.batch);
    }
    emit(std::move(emission), pipelineCtx);
}

void BatchInferenceOperatorHandler::finishInputBuffer(
    const Timestamp watermark, const SequenceData sequenceData, const OriginId originId, PipelineExecutionContext& pipelineCtx)
{
    std::optional<Emission> emission;
    {
        const std::scoped_lock lock(mutex);
        std::ignore = watermarkProcessor->updateWatermark(watermark, sequenceData, originId);
        if (outputWatermark() > lastEmittedWatermark)
        {
            emission = prepareEmission(nullptr);
        }
    }
    if (emission.has_value())
    {
        emit(std::move(emission.value()), pipelineCtx);
    }
}

void BatchInferenceOperatorHandler::flush(PipelineExecutionContext& pipelineCtx)
{
    std::vector<Emission> emissions;
    {
        const std::scoped_lock lock(mutex);
        /// The pipeline terminates once all of its tasks are done, so no record is still being written.
        const auto batches = openBatches;
        for (const auto& batch : batches)
        {
            const auto reserved = batch->reservedSlots();
            const auto committed = batch->committed.load(std::memory_order_acquire);
            INVARIANT(committed == reserved, "Flushing an inference batch with {} of {} reserved records written", committed, reserved);
            /// Seal the batch, so a worker that still refers to it cannot claim a slot of an emitted batch.
            batch->claims.fetch_add(batch->capacity, std::memory_order_relaxed);
            if (committed > 0)
            {
                emissions.push_back(prepareEmission(batch));
            }
            else
            {
                openBatches.remove(batch);
            }
        }
        current.reset();
    }
    for (auto& emission : emissions)
    {
        emit(std::move(emission), pipelineCtx);
    }
}

Timestamp BatchInferenceOperatorHandler::outputWatermark() const
{
    auto watermark = watermarkProcessor->getCurrentWatermark();
    for (const auto& batch : openBatches)
    {
        /// A batch is started by the worker that claims its first slot, so every open batch holds a record.
        watermark = std::min(watermark, batch->lowerBound);
    }
    return watermark;
}

BatchInferenceOperatorHandler::Emission BatchInferenceOperatorHandler::prepareEmission(const std::shared_ptr<Batch>& batch)
{
    /// Both the sequence number and the watermark are taken under the lock, so a buffer with a higher sequence number
    /// never carries a lower watermark. The buffers may still be emitted out of order, which the sequence numbers allow.
    Emission emission;
    if (batch != nullptr)
    {
        openBatches.remove(batch);
        emission.numberOfRecords = batch->committed.load(std::memory_order_acquire);
        if (const auto oldest = batch->oldestCreation.load(std::memory_order_relaxed); oldest != Timestamp::INVALID_VALUE)
        {
            emission.creationTimestamp = Timestamp(oldest);
        }
        emission.gatherTime = std::chrono::steady_clock::now() - batch->started;
        emission.full = emission.numberOfRecords == batch->capacity;
        emission.batch = std::move(batch->buffer);
    }
    const auto watermark = std::max(outputWatermark(), lastEmittedWatermark);
    lastEmittedWatermark = watermark;
    emission.sequenceNumber = SequenceNumber(nextSequenceNumber++);
    emission.watermark = watermark;
    return emission;
}

void BatchInferenceOperatorHandler::emit(Emission emission, PipelineExecutionContext& pipelineCtx) const
{
    /// A batch is emitted in its own buffer with the number of tuples equal to the number of records.
    auto tupleBuffer = emission.batch.has_value() ? std::move(emission.batch.value()) : pipelineCtx.allocateTupleBuffer();
    tupleBuffer.setOriginId(outputOriginId);
    tupleBuffer.setSequenceNumber(emission.sequenceNumber);
    tupleBuffer.setChunkNumber(INITIAL_CHUNK_NUMBER);
    tupleBuffer.setLastChunk(true);
    tupleBuffer.setWatermark(emission.watermark);
    tupleBuffer.setCreationTimestampInMS(emission.creationTimestamp.value_or(Timestamp::nowInMilliseconds()));
    tupleBuffer.setNumberOfTuples(0);
    if (emission.numberOfRecords > 0)
    {
        /// The records were written into their slots without the PagedVector counting them, so count them here.
        auto pagedVector = PagedVector::load(tupleBuffer);
        for (uint64_t record = 0; record < emission.numberOfRecords; ++record)
        {
            pagedVector.incrementNumberOfRecords();
        }
        tupleBuffer.setNumberOfTuples(emission.numberOfRecords);
    }

    if (statistics != nullptr && emission.gatherTime.has_value() && pipelineCtx.getRuntimeStatistics() != nullptr)
    {
        statistics->recordGatheredBatch(pipelineCtx.getWorkerThreadId(), emission.full, *emission.gatherTime);
    }

    NES_TRACE(
        "Emitting inference batch of {} records with sequence number {} and watermark {}",
        tupleBuffer.getNumberOfTuples(),
        tupleBuffer.getSequenceNumber(),
        emission.watermark);
    pipelineCtx.emitBuffer(tupleBuffer);
}

}
