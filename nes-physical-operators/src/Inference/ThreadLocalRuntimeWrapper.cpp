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

#include <Inference/ThreadLocalRuntimeWrapper.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

#include <Identifiers/Identifiers.hpp>
#include <Interface/PagedVector/PagedVector.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <ErrorHandling.hpp>
#include <InferenceRuntime.hpp>
#include <Model.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES::detail
{

ThreadLocalRuntimeWrapper::ThreadLocalRuntimeWrapper(
    CompiledModel model, const size_t batchSize, std::shared_ptr<InferenceOperatorStatistics> statistics)
    : model(std::move(model)), batchSize(batchSize), statistics(std::move(statistics))
{
    PRECONDITION(batchSize > 0, "Inference batch size must be larger than zero");
}

void ThreadLocalRuntimeWrapper::setup(const size_t numThreads)
{
    runtimes.clear();
    runtimes.reserve(numThreads);
    for (size_t i = 0; i < numThreads; ++i)
    {
        runtimes.emplace_back();
        runtimes.back().setup(model, batchSize);
    }
    batches.assign(numThreads, std::nullopt);
    overflows.assign(numThreads, {});
}

void ThreadLocalRuntimeWrapper::registerStatistics(const PipelineExecutionContext& pipelineCtx)
{
    auto* registry = pipelineCtx.getRuntimeStatistics();
    if (statistics == nullptr || registry == nullptr)
    {
        return;
    }
    statistics->setup(pipelineCtx.getNumberOfWorkerThreads());
    statistics->setPipelineId(pipelineCtx.getPipelineId());
    registry->registerInferenceOperator(pipelineCtx.getQueryId(), statistics);
    countedStatistics = statistics.get();
}

InferenceRuntime& ThreadLocalRuntimeWrapper::getHandle(const WorkerThreadId thread)
{
    return runtimes[thread.getRawValue() % runtimes.size()];
}

void ThreadLocalRuntimeWrapper::infer(const WorkerThreadId thread, int8_t* input, const uint64_t records)
{
    auto& runtime = getHandle(thread);
    const auto run = [&runtime, input]
    {
        if (input == nullptr)
        {
            runtime.infer();
        }
        else
        {
            /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) int8_t* from nautilus back to the runtime's std::byte*
            runtime.infer(reinterpret_cast<std::byte*>(input));
        }
    };
    if (countedStatistics == nullptr)
    {
        run();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    run();
    countedStatistics->recordCall(thread, records, std::chrono::steady_clock::now() - start);
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the runtime's std::byte* as the int8_t* the statistics read
    countedStatistics->recordConfidences(thread, reinterpret_cast<const int8_t*>(runtime.getOutputData()), records);
}

TupleBuffer* ThreadLocalRuntimeWrapper::getBatch(const WorkerThreadId thread)
{
    auto& batch = batches[thread.getRawValue() % batches.size()];
    INVARIANT(batch.has_value(), "The batch of worker thread {} was not reset before it was used", thread);
    return &batch.value();
}

void ThreadLocalRuntimeWrapper::resetBatch(const WorkerThreadId thread, AbstractBufferProvider& bufferProvider, const uint64_t tupleSize)
{
    overflows[thread.getRawValue() % overflows.size()].clear();
    auto& batch = batches[thread.getRawValue() % batches.size()];
    /// A batch without child buffers (no VARSIZED values) is emptied in place, which saves an unpooled allocation and
    /// release per flush. Child buffers cannot be detached, so a batch with any is replaced to release them.
    if (batch.has_value() && batch->getNumberOfChildBuffers() == 0)
    {
        initBatchBuffer(*batch, bufferProvider, tupleSize);
        return;
    }
    batch = createBatchBuffer(bufferProvider, batchSize, tupleSize);
}

void ThreadLocalRuntimeWrapper::ensureEmptyBatch(
    const WorkerThreadId thread, AbstractBufferProvider& bufferProvider, const uint64_t tupleSize)
{
    auto& batch = batches[thread.getRawValue() % batches.size()];
    if (!batch.has_value() || PagedVector::load(*batch).getTotalNumberOfRecords() > 0)
    {
        overflows[thread.getRawValue() % overflows.size()].clear();
        batch = createBatchBuffer(bufferProvider, batchSize, tupleSize);
    }
}

void ThreadLocalRuntimeWrapper::releaseBatches()
{
    std::ranges::fill(batches, std::nullopt);
    std::ranges::for_each(overflows, [](auto& copies) { copies.clear(); });
}

uint64_t ThreadLocalRuntimeWrapper::storeOverflow(
    const WorkerThreadId thread, AbstractBufferProvider& bufferProvider, const int8_t* content, const uint64_t size)
{
    auto& copies = overflows[thread.getRawValue() % overflows.size()];
    copies.push_back(copyToUnpooledBuffer(bufferProvider, content, size));
    return copies.size() - 1;
}

int8_t* ThreadLocalRuntimeWrapper::loadOverflow(const WorkerThreadId thread, const uint64_t handle)
{
    auto& copies = overflows[thread.getRawValue() % overflows.size()];
    INVARIANT(handle < copies.size(), "Worker thread {} has no overflow copy {}", thread, handle);
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) TupleBuffer hands out byte spans
    return reinterpret_cast<int8_t*>(copies[handle].getAvailableMemoryArea<>().data());
}

TupleBuffer copyToUnpooledBuffer(AbstractBufferProvider& bufferProvider, const int8_t* content, const uint64_t size)
{
    auto buffer = bufferProvider.getUnpooledBuffer(size);
    if (!buffer.has_value())
    {
        throw CannotAllocateBuffer("No unpooled buffer available for a {}-byte model input of an inference batch", size);
    }
    std::memcpy(buffer->getAvailableMemoryArea<>().data(), content, size);
    buffer->setNumberOfTuples(size);
    return std::move(buffer.value());
}

TupleBuffer createBatchBuffer(AbstractBufferProvider& bufferProvider, const uint64_t batchSize, const uint64_t tupleSize)
{
    auto buffer = bufferProvider.getUnpooledBuffer(PagedVector::getMainBufferSize() + (batchSize * tupleSize));
    if (!buffer.has_value())
    {
        throw CannotAllocateBuffer("No unpooled buffer available for an inference batch of {} records", batchSize);
    }
    initBatchBuffer(buffer.value(), bufferProvider, tupleSize);
    return std::move(buffer.value());
}

void initBatchBuffer(TupleBuffer& buffer, const AbstractBufferProvider& bufferProvider, const uint64_t tupleSize)
{
    /// All records of a batch are stored inline. The page size only matters should a batch ever exceed its inline
    /// capacity, so it just has to hold one record.
    const auto pageSize = std::max<uint64_t>(bufferProvider.getBufferSize(), PagedVector::Page::getHeaderSize() + tupleSize + 1);
    PagedVector::init(buffer, pageSize, tupleSize, true);
}

void setupRuntimesProxy(ThreadLocalRuntimeWrapper* runtimes, PipelineExecutionContext* pipelineCtx)
{
    runtimes->setup(pipelineCtx->getNumberOfWorkerThreads());
    runtimes->registerStatistics(*pipelineCtx);
}

int8_t* getInputTensorProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) std::byte* to int8_t* for nautilus pointer arithmetic
    return reinterpret_cast<int8_t*>(runtimes->getHandle(thread).getInputData());
}

int8_t* getOutputTensorProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) std::byte* to int8_t* for nautilus pointer arithmetic
    return reinterpret_cast<int8_t*>(runtimes->getHandle(thread).getOutputData());
}

void inferProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    runtimes->infer(thread, nullptr, 1);
}

void inferWithInputProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread, int8_t* input, const uint64_t records)
{
    PRECONDITION(input != nullptr, "the input tensor should not be null");
    runtimes->infer(thread, input, records);
}

TupleBuffer* getBatchProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    return runtimes->getBatch(thread);
}

void resetBatchProxy(
    ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread, AbstractBufferProvider* bufferProvider, const uint64_t tupleSize)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    runtimes->resetBatch(thread, *bufferProvider, tupleSize);
}

void ensureEmptyBatchProxy(
    ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread, AbstractBufferProvider* bufferProvider, const uint64_t tupleSize)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    runtimes->ensureEmptyBatch(thread, *bufferProvider, tupleSize);
}

void releaseBatchesProxy(ThreadLocalRuntimeWrapper* runtimes)
{
    runtimes->releaseBatches();
}

uint64_t storeOverflowProxy(
    ThreadLocalRuntimeWrapper* runtimes,
    const WorkerThreadId thread,
    AbstractBufferProvider* bufferProvider,
    const int8_t* content,
    const uint64_t size)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    return runtimes->storeOverflow(thread, *bufferProvider, content, size);
}

int8_t* loadOverflowProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread, const uint64_t handle)
{
    return runtimes->loadOverflow(thread, handle);
}

}
