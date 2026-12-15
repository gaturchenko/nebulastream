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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/Execution/OperatorHandler.hpp>
#include <Runtime/QueryTerminationType.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <Sequencing/SequenceData.hpp>
#include <Time/Timestamp.hpp>
#include <Watermark/MultiOriginWatermarkProcessor.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES
{

/// Gathers the records of many input buffers into batches for cross-buffer batched inference and hands each full
/// batch to the inference pipeline. A batch is one buffer, pooled if it fits and one is free, with two parts: the main buffer of a
/// PagedVector that stores its records without their model input inline, and, from `tensorOffset`, its input tensor, which holds
/// the model input of the n-th record in slot n.
/// The varsized values of the records and the full copies of oversized model inputs are its children.
/// The batch buffer itself is emitted with the number of records in the batch as its number of tuples, so a batch
/// costs one allocation and one release.
///
/// Worker threads append records concurrently, and a record normally takes no lock:
/// (1) a worker claims the next slot of the batch being gathered with an atomic increment,
/// (2) writes its record and model input into that slot, and
/// (3) commits it with another. The worker whose commit completes a full batch emits it.
/// The handler's lock is only taken to start a new batch once the current one has no free slot, to emit a batch,
/// and to update the watermark. Attaching varsized data to a batch takes a lock of that batch.
///
/// As batches mix records of several input buffers, the handler numbers the emitted buffers itself and
/// derives their watermarks from the input watermarks.
class BatchInferenceOperatorHandler final : public OperatorHandler
{
public:
    /// `tupleSize` is the size of a batch record, `inputTupleSize` the size of a record's slot in the input tensor.
    /// `batchSize` is the largest batch, which sizes the batch buffers. A new batch gathers `activeBatchSize` records, at
    /// most `batchSize`, which an adaptive optimizer may change while the query runs; without it every batch is full size.
    /// If the worker collects runtime statistics, the handler counts how long its batches take to gather in `statistics`.
    BatchInferenceOperatorHandler(
        std::vector<OriginId> inputOriginIds,
        OriginId outputOriginId,
        uint64_t batchSize,
        uint64_t tupleSize,
        uint64_t inputTupleSize,
        std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr,
        std::shared_ptr<const std::atomic<uint64_t>> activeBatchSize = nullptr);

    /// The offset of the input tensor in a batch buffer of `batchSize` records of `tupleSize` bytes.
    [[nodiscard]] static uint64_t tensorOffset(uint64_t batchSize, uint64_t tupleSize);

    void start(PipelineExecutionContext&) override { }

    /// The last partial batch is emitted by `flush`, which the pipeline's terminate calls.
    void stop(QueryTerminationType, PipelineExecutionContext&) override { }

    /// Prepares the state of `numberOfWorkerThreads` workers. Must be called before the first record is reserved,
    /// while no worker runs the pipeline; the batching operator calls it from its setup.
    void setup(uint64_t numberOfWorkerThreads);

    /// Reserves the next slot of the batch being gathered for `worker`, creating a batch if there is none or the
    /// current one is full, and returns the address the record is written to. Every reservation has to be followed by
    /// `commitRecord`.
    [[nodiscard]] int8_t* reserveRecord(WorkerThreadId worker, AbstractBufferProvider& bufferProvider);

    /// The slot of the input tensor that the model input of the record `worker` reserved is written to.
    [[nodiscard]] int8_t* reservedTensorSlot(WorkerThreadId worker);

    /// Allocates `size` bytes of var-sized data for the record `worker` reserved, attaches them to its batch, and points
    /// the VariableSizedAccess at `fieldSlot` to them. Returns the address the data is written to.
    [[nodiscard]] int8_t* allocateVarSized(WorkerThreadId worker, AbstractBufferProvider& bufferProvider, int8_t* fieldSlot, uint64_t size);

    /// Stores a full copy of an oversized VARSIZED model input, called only for a blob longer than its tensor slot.
    /// The copy is a new unpooled buffer, attached as a child of that record's batch buffer and passed to the inference pipeline.
    /// Returns the child's index, the handle that ModelTensorAccess::readInput later resolves to the copy.
    [[nodiscard]] uint64_t
    storeOverflow(WorkerThreadId worker, AbstractBufferProvider& bufferProvider, const int8_t* content, uint64_t size);

    /// Counts the record `worker` reserved as written, and emits its batch if that was the last record of a full batch.
    /// `creationTimestamp` is the creation timestamp of the record's input buffer. A batch carries the oldest of those of
    /// its records, so the latency measured downstream is that of its oldest record.
    void commitRecord(WorkerThreadId worker, PipelineExecutionContext& pipelineCtx, Timestamp creationTimestamp);

    /// Accounts for a processed input buffer and emits a watermark-only buffer if the output watermark advanced.
    void finishInputBuffer(Timestamp watermark, SequenceData sequenceData, OriginId originId, PipelineExecutionContext& pipelineCtx);

    /// Emits the batches being gathered, whatever their size. Called once the input has ended.
    void flush(PipelineExecutionContext& pipelineCtx);

private:
    struct Batch
    {
        Batch(TupleBuffer buffer, uint64_t tensorOffset, Timestamp lowerBound, uint64_t capacity);

        [[nodiscard]] uint64_t reservedSlots() const;

        /// Moved out when the batch is emitted. Only the workers that claimed a slot touch it before.
        TupleBuffer buffer;
        /// The addresses of slot 0 of the records and of the tensor; slot n lies n record or tensor slot sizes behind.
        /// Taken once, so a reservation does not copy the shared tuple buffer, which would bounce its reference count
        /// between the workers.
        int8_t* firstRecord;
        int8_t* firstTensorSlot;
        /// The input watermark when the batch was started, a lower bound of its records' timestamps. Constant.
        Timestamp lowerBound;
        /// The number of records the batch gathers, at most the handler's batch size. Constant.
        uint64_t capacity;
        /// When the first record claimed a slot of the batch, which starts it. Constant.
        std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        /// Slots claimed by fetch_add.
        std::atomic<uint64_t> claims{0};
        /// Records written. The worker whose commit brings it to batchSize emits the batch.
        std::atomic<uint64_t> committed{0};
        /// The oldest creation timestamp of the input buffers of its records, INVALID_VALUE before the first commit.
        /// Lowered before a record is committed, so the commit that completes the batch sees the final value.
        std::atomic<Timestamp::Underlying> oldestCreation{Timestamp::INVALID_VALUE};
        /// Guards attaching child buffers, which TupleBuffer does not synchronize.
        std::mutex childMutex;
    };

    /// A buffer to emit, numbered and stamped under the lock, and emitted after it is released.
    struct Emission
    {
        /// The buffer and record count of the batch, or none for a watermark-only buffer.
        std::optional<TupleBuffer> batch;
        uint64_t numberOfRecords = 0;
        /// The oldest creation timestamp of the batch's records, none for a watermark-only buffer.
        std::optional<Timestamp> creationTimestamp;
        /// How long the batch took to gather, none for a watermark-only buffer.
        std::optional<std::chrono::nanoseconds> gatherTime;
        /// Whether the batch gathered its capacity.
        bool full = false;
        SequenceNumber sequenceNumber{SequenceNumber::INITIAL};
        Timestamp watermark{Timestamp::INITIAL_VALUE};
    };

    /// What a worker reserved, written and read only by that worker. Padded, so the workers do not share a cache line.
    struct alignas(64) WorkerState
    {
        /// The batch the worker claims its next slot from without the lock and keeps alive for that.
        /// A batch emitted meanwhile is full, so the claim fails, and the worker fetches the current batch under the lock.
        std::shared_ptr<Batch> batch;
        /// The slot of `batch` reserved and not committed yet, if `reserved`.
        uint64_t slot = 0;
        bool reserved = false;
    };

    /// The state of `worker`, which has to hold a reservation if `requireReservation`.
    [[nodiscard]] WorkerState& stateOf(WorkerThreadId worker, bool requireReservation);
    /// Claims a slot of the current batch for `state`, starting a new batch while the current one is full. Requires the lock.
    void claimUnderLock(WorkerState& state, AbstractBufferProvider& bufferProvider);
    /// The watermark the next emitted buffer may carry. Requires the lock.
    [[nodiscard]] Timestamp outputWatermark() const;
    /// Numbers `batch`, or a watermark-only buffer without one, and stamps it with the watermark.
    /// Takes the batch's buffer and removes it from the open batches. Requires the lock.
    [[nodiscard]] Emission prepareEmission(const std::shared_ptr<Batch>& batch);
    /// Allocates and emits the buffer of `emission`. Must not hold the lock, as allocating may wait for a free buffer.
    void emit(Emission emission, PipelineExecutionContext& pipelineCtx) const;

    OriginId outputOriginId;
    uint64_t batchSize;
    uint64_t tupleSize;
    uint64_t inputTupleSize;
    std::shared_ptr<InferenceOperatorStatistics> statistics;
    std::shared_ptr<const std::atomic<uint64_t>> activeBatchSize;
    std::unique_ptr<MultiOriginWatermarkProcessor> watermarkProcessor;

    /// Sized by `setup`, before the workers run, and not resized afterwards, so every worker may access its own state
    /// without the lock.
    std::vector<WorkerState> workers;

    std::mutex mutex;
    /// The batch new records are claimed from. Requires the lock; workers keep their own reference to claim from.
    std::shared_ptr<Batch> current;
    /// The batches that were not emitted yet, oldest first. Requires the lock.
    std::list<std::shared_ptr<Batch>> openBatches;
    SequenceNumber::Underlying nextSequenceNumber = SequenceNumber::INITIAL;
    Timestamp lastEmittedWatermark{Timestamp::INITIAL_VALUE};
};

}
