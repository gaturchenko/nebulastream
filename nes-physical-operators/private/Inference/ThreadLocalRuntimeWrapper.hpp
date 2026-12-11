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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <Identifiers/Identifiers.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <InferenceRuntime.hpp>
#include <Model.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES::detail
{

/// Per-operator pool of inference runtimes, one per worker thread. Owns the compiled model (for deferred init at
/// setup) and the thread-local runtime vector. Every runtime is set up for `batchSize` tuples per inference.
/// For intra-buffer batching it also holds, per worker thread, the PagedVector that gathers the thread's batch and the
/// full copies of the batch's VARSIZED model inputs that are longer than their tensor slot.
/// If it has `statistics` and the worker collects runtime statistics, it registers them at setup and counts every model
/// call of the operator in them.
struct ThreadLocalRuntimeWrapper
{
    ThreadLocalRuntimeWrapper(CompiledModel model, size_t batchSize, std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr);

    void setup(size_t numThreads);

    /// Registers the statistics with the registry of `pipelineCtx`, if both exist, and from then on counts the model calls.
    void registerStatistics(const PipelineExecutionContext& pipelineCtx);

    [[nodiscard]] InferenceRuntime& getHandle(WorkerThreadId thread);

    /// Runs the model of `thread` over `records` records, on `input` if given, otherwise on the runtime's own input buffer.
    void infer(WorkerThreadId thread, int8_t* input, uint64_t records);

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

    CompiledModel model;
    size_t batchSize;
    std::vector<InferenceRuntime> runtimes;
    std::vector<std::optional<TupleBuffer>> batches;
    std::vector<std::vector<TupleBuffer>> overflows;
    std::shared_ptr<InferenceOperatorStatistics> statistics;
    /// The statistics once they are registered, null while calls are not counted.
    InferenceOperatorStatistics* countedStatistics = nullptr;
};

/// Creates the main buffer of an empty PagedVector that holds `batchSize` records of `tupleSize` bytes inline, so a
/// batch needs no further buffer than those of its VARSIZED values.
TupleBuffer createBatchBuffer(AbstractBufferProvider& bufferProvider, uint64_t batchSize, uint64_t tupleSize);

/// Copies the `size` bytes at `content` into a new unpooled buffer of that size.
TupleBuffer copyToUnpooledBuffer(AbstractBufferProvider& bufferProvider, const int8_t* content, uint64_t size);

/// Turns `buffer`, the main buffer of a batch without child buffers, into an empty batch of records of `tupleSize` bytes.
void initBatchBuffer(TupleBuffer& buffer, const AbstractBufferProvider& bufferProvider, uint64_t tupleSize);

/// Proxies for nautilus::invoke
void setupRuntimesProxy(ThreadLocalRuntimeWrapper* runtimes, PipelineExecutionContext* pipelineCtx);
int8_t* getInputTensorProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
int8_t* getOutputTensorProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
void inferProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread);
/// Infers with `input`, a batch of `records` records held outside the runtime and zero-padded to the runtime's input size,
/// instead of its own input buffer.
void inferWithInputProxy(ThreadLocalRuntimeWrapper* runtimes, WorkerThreadId thread, int8_t* input, uint64_t records);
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
