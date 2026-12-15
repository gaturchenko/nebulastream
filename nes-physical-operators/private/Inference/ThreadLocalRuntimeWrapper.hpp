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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <Inference/InferenceVariants.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorControl.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <InferenceRuntime.hpp>
#include <Model.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES::detail
{

/// The inference runtimes of an operator, one per worker thread, and the setting they run.
///
/// The operator runs one setting at a time: a model, the declared one or its int8 variant, and a batch size up to the one
/// it was compiled with (`maxBatchSize`), which candidate batch sizes divide. Switching to another setting compiles its
/// runtimes in the background and then replaces the active set between two model calls. A worker thread picks up the
/// active set when it starts a batch and keeps it until its next batch.
///
/// The model input of a batch lives outside the runtimes, in a tensor of `maxBatchSize` slots: the worker's staging
/// tensor, or the batch buffer of cross-buffer batching. A batch of n records is inferred in chunks of the batch size of
/// the set the worker picked up, so a batch gathered before a switch is still inferred correctly after it.
///
/// For intra-buffer batching it also holds, per worker thread, the PagedVector that gathers the thread's batch and the
/// full copies of the batch's VARSIZED model inputs that are longer than their tensor slot.
/// If it has `statistics` and the worker collects runtime statistics, it registers them and its knobs at setup and counts
/// every model call of the operator in them.
class ThreadLocalRuntimeWrapper final : public InferenceOperatorControl, public std::enable_shared_from_this<ThreadLocalRuntimeWrapper>
{
public:
    ThreadLocalRuntimeWrapper(
        InferenceVariants variants, size_t maxBatchSize, std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr);
    ~ThreadLocalRuntimeWrapper() override;

    ThreadLocalRuntimeWrapper(const ThreadLocalRuntimeWrapper&) = delete;
    ThreadLocalRuntimeWrapper& operator=(const ThreadLocalRuntimeWrapper&) = delete;
    ThreadLocalRuntimeWrapper(ThreadLocalRuntimeWrapper&&) = delete;
    ThreadLocalRuntimeWrapper& operator=(ThreadLocalRuntimeWrapper&&) = delete;

    /// Compiles the runtimes of the initial setting, the declared model at the largest batch size, for `numThreads`
    /// worker threads.
    void setup(size_t numThreads);

    /// Registers the statistics and the knobs with the registry of `pipelineCtx`, if both exist, and from then on counts
    /// the model calls.
    void registerStatistics(const PipelineExecutionContext& pipelineCtx);

    /// The staging tensor of `thread`, `maxBatchSize` input slots.
    [[nodiscard]] int8_t* getStagingTensor(WorkerThreadId thread);

    /// Picks up the active set of runtimes for the next batch of `thread` and returns its batch size, the size of the
    /// chunks the batch is inferred in.
    [[nodiscard]] uint64_t beginBatch(WorkerThreadId thread);

    /// Runs the runtime that `thread` picked up over `records` records, padding excluded, at `input`, which holds a full
    /// chunk, zero-padded. Returns the output tensor, valid until the next call of `thread`.
    [[nodiscard]] int8_t* inferChunk(WorkerThreadId thread, int8_t* input, uint64_t records);

    /// The batch size intra-buffer batching gathers, at most `maxBatchSize`.
    [[nodiscard]] uint64_t getActiveBatchSize() const;

    /// The main buffer of the PagedVector that gathers the batch of `thread`. Valid after `resetBatch`.
    [[nodiscard]] TupleBuffer* getBatch(WorkerThreadId thread);

    /// Empties the batch of `thread`, releasing the records of the previous batch. Reuses the batch's buffer unless it
    /// holds VARSIZED values.
    void resetBatch(WorkerThreadId thread, AbstractBufferProvider& bufferProvider, uint64_t tupleSize);

    /// Makes sure `thread` has an empty batch: creates it on first use and replaces a batch that still holds records,
    /// which only happens if processing an earlier buffer failed before its batch was flushed.
    void ensureEmptyBatch(WorkerThreadId thread, AbstractBufferProvider& bufferProvider, uint64_t tupleSize);

    /// Releases the batches of all threads, so no buffer outlives the query.
    void releaseBatches();

    /// Keeps a full copy of the `size` bytes at `content` with the batch of `thread` and returns its handle. The copy
    /// lives until the batch is reset.
    [[nodiscard]] uint64_t
    storeOverflow(WorkerThreadId thread, AbstractBufferProvider& bufferProvider, const int8_t* content, uint64_t size);

    /// The address of the copy stored under `handle` with the batch of `thread`.
    [[nodiscard]] int8_t* loadOverflow(WorkerThreadId thread, uint64_t handle);

    [[nodiscard]] OperatorId getOperatorId() const override;
    [[nodiscard]] std::vector<uint64_t> getCandidateBatchSizes() const override;
    [[nodiscard]] bool hasInt8Variant() const override;
    [[nodiscard]] std::optional<double> getMaxConfidenceDrop() const override;
    [[nodiscard]] InferenceSetting getActiveSetting() const override;
    [[nodiscard]] bool isSwitching() const override;
    bool requestSetting(InferenceSetting setting) override;
    [[nodiscard]] std::shared_ptr<InferenceSwitchLog> getSwitchLog() const override;

private:
    struct RuntimeSet
    {
        RuntimeSet() = default;
        RuntimeSet(const RuntimeSet&) = delete;
        RuntimeSet& operator=(const RuntimeSet&) = delete;
        RuntimeSet(RuntimeSet&&) = delete;
        RuntimeSet& operator=(RuntimeSet&&) = delete;
        /// Frees the runtimes, then calls `onRelease`, so it sees the memory without them.
        ~RuntimeSet();

        InferenceSetting setting;
        std::vector<InferenceRuntime> runtimes;
        /// Set when the set is replaced, called once the last worker thread let go of it.
        std::function<void()> onRelease;
    };

    /// Written and read only by its worker thread, except `staging`, which is allocated at setup.
    struct alignas(64) ThreadState
    {
        std::shared_ptr<RuntimeSet> pinned;
        uint64_t generation = UINT64_MAX;
        /// NOLINTNEXTLINE(modernize-avoid-c-arrays) dynamic byte buffer requires array form
        std::unique_ptr<std::byte[]> staging;
    };

    [[nodiscard]] std::shared_ptr<RuntimeSet> compile(InferenceSetting setting) const;
    [[nodiscard]] ThreadState& stateOf(WorkerThreadId thread);

    InferenceVariants variants;
    size_t maxBatchSize;
    std::vector<uint64_t> candidateBatchSizes;
    size_t numberOfThreads = 0;

    /// Shared with the optimizer, which may read it after the operator is gone. Declared before the runtime sets, so it
    /// outlives them and records their release when the operator is destroyed.
    std::shared_ptr<InferenceSwitchLog> switchLog = std::make_shared<InferenceSwitchLog>();

    /// Guards `active`; a worker only takes it when the generation changed.
    mutable std::mutex activeMutex;
    std::shared_ptr<RuntimeSet> active;
    std::atomic<uint64_t> generation{0};
    std::vector<ThreadState> threads;

    std::vector<std::optional<TupleBuffer>> batches;
    std::vector<std::vector<TupleBuffer>> overflows;
    std::shared_ptr<InferenceOperatorStatistics> statistics;
    /// The statistics once they are registered, null while calls are not counted.
    InferenceOperatorStatistics* countedStatistics = nullptr;

    std::atomic<bool> switching{false};
    /// Declared last, so it is joined before the state it compiles into is destroyed.
    std::jthread switcher;
};

/// Creates the main buffer of an empty PagedVector that holds `batchSize` records of `tupleSize` bytes inline, so a
/// batch needs no further buffer than those of its VARSIZED values.
TupleBuffer createBatchBuffer(AbstractBufferProvider& bufferProvider, uint64_t batchSize, uint64_t tupleSize);

/// Copies the `size` bytes at `content` into a new unpooled buffer of that size.
TupleBuffer copyToUnpooledBuffer(AbstractBufferProvider& bufferProvider, const int8_t* content, uint64_t size);

/// Turns `buffer`, the main buffer of a batch without child buffers, into an empty batch of records of `tupleSize` bytes.
void initBatchBuffer(TupleBuffer& buffer, const AbstractBufferProvider& bufferProvider, uint64_t tupleSize);

/// The batch sizes an operator compiled for `maxBatchSize` can switch between: the powers of two that divide it, and
/// itself, ascending.
std::vector<uint64_t> candidateBatchSizesFor(uint64_t maxBatchSize);

/// Proxies for nautilus::invoke
void setupRuntimesProxy(ThreadLocalRuntimeWrapper* runtimes, PipelineExecutionContext* pipelineCtx);
int8_t* getStagingTensorProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
uint64_t beginBatchProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
int8_t* inferChunkProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread, int8_t* input, uint64_t records);
uint64_t activeBatchSizeProxy(ThreadLocalRuntimeWrapper* runtimes);
TupleBuffer* getBatchProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
void resetBatchProxy(
    ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread, AbstractBufferProvider* bufferProvider, uint64_t tupleSize);
void ensureEmptyBatchProxy(
    ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread, AbstractBufferProvider* bufferProvider, uint64_t tupleSize);
void releaseBatchesProxy(ThreadLocalRuntimeWrapper* runtimes);
uint64_t storeOverflowProxy(
    ThreadLocalRuntimeWrapper* runtimes,
    WorkerThreadId thread,
    AbstractBufferProvider* bufferProvider,
    const int8_t* content,
    uint64_t size);
int8_t* loadOverflowProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread, uint64_t handle);

}
