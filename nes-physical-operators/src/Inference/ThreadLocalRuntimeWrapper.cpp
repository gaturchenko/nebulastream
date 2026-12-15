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
#include <vector>
#include <Util/Logger/Logger.hpp>

#include <Identifiers/Identifiers.hpp>
#include <Interface/PagedVector/PagedVector.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <RuntimeStatistics/ProcessMemory.hpp>
#include <ErrorHandling.hpp>
#include <InferenceRuntime.hpp>
#include <Model.hpp>
#include <PipelineExecutionContext.hpp>

namespace NES::detail
{

std::vector<uint64_t> candidateBatchSizesFor(const uint64_t maxBatchSize)
{
    std::vector<uint64_t> candidates;
    for (uint64_t batchSize = 1; batchSize < maxBatchSize; batchSize *= 2)
    {
        if (maxBatchSize % batchSize == 0)
        {
            candidates.push_back(batchSize);
        }
    }
    candidates.push_back(maxBatchSize);
    return candidates;
}

ThreadLocalRuntimeWrapper::ThreadLocalRuntimeWrapper(
    InferenceVariants variants, const size_t maxBatchSize, std::shared_ptr<InferenceOperatorStatistics> statistics)
    : variants(std::move(variants))
    , maxBatchSize(maxBatchSize)
    , candidateBatchSizes(candidateBatchSizesFor(maxBatchSize))
    , statistics(std::move(statistics))
{
    PRECONDITION(maxBatchSize > 0, "Inference batch size must be larger than zero");
    if (this->variants.activeBatchSize == nullptr)
    {
        this->variants.activeBatchSize = std::make_shared<std::atomic<uint64_t>>(maxBatchSize);
    }
    this->variants.activeBatchSize->store(maxBatchSize);
}

ThreadLocalRuntimeWrapper::~ThreadLocalRuntimeWrapper() = default;

ThreadLocalRuntimeWrapper::RuntimeSet::~RuntimeSet()
{
    runtimes.clear();
    if (onRelease)
    {
        try
        {
            onRelease();
        }
        catch (...)
        {
            tryLogCurrentException();
        }
    }
}

std::shared_ptr<InferenceSwitchLog> ThreadLocalRuntimeWrapper::getSwitchLog() const
{
    return switchLog;
}

std::shared_ptr<ThreadLocalRuntimeWrapper::RuntimeSet> ThreadLocalRuntimeWrapper::compile(const InferenceSetting setting) const
{
    const auto& model = setting.int8 ? variants.int8Variant.value() : variants.model;
    auto set = std::make_shared<RuntimeSet>();
    set->setting = setting;
    set->runtimes.reserve(numberOfThreads);
    for (size_t thread = 0; thread < numberOfThreads; ++thread)
    {
        set->runtimes.emplace_back();
        set->runtimes.back().setup(model, setting.batchSize);
    }
    return set;
}

void ThreadLocalRuntimeWrapper::setup(const size_t numThreads)
{
    PRECONDITION(numThreads > 0, "Inference needs at least one worker thread");
    numberOfThreads = numThreads;
    const auto residentBefore = residentMemoryBytes();
    const auto start = std::chrono::steady_clock::now();
    auto initial = compile({.batchSize = maxBatchSize, .int8 = false});
    switchLog->push(
        {.kind = InferenceSwitchEvent::Kind::Initial,
         .from = initial->setting,
         .to = initial->setting,
         .runtimes = numThreads,
         .time = std::chrono::system_clock::now(),
         .duration = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start),
         .residentBytesBefore = residentBefore,
         .residentBytesAfter = residentMemoryBytes()});
    {
        const std::scoped_lock lock(activeMutex);
        active = std::move(initial);
    }
    generation.fetch_add(1);
    threads = std::vector<ThreadState>(numThreads);
    for (auto& state : threads)
    {
        /// NOLINTNEXTLINE(modernize-avoid-c-arrays) dynamic byte buffer requires array form
        state.staging = std::make_unique<std::byte[]>(maxBatchSize * variants.model.inputSize());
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
    registry->registerInferenceControl(pipelineCtx.getQueryId(), weak_from_this());
    countedStatistics = statistics.get();
}

ThreadLocalRuntimeWrapper::ThreadState& ThreadLocalRuntimeWrapper::stateOf(const WorkerThreadId thread)
{
    PRECONDITION(!threads.empty(), "The inference runtimes were not set up");
    return threads[thread.getRawValue() % threads.size()];
}

int8_t* ThreadLocalRuntimeWrapper::getStagingTensor(const WorkerThreadId thread)
{
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) std::byte* to int8_t* for nautilus pointer arithmetic
    return reinterpret_cast<int8_t*>(stateOf(thread).staging.get());
}

uint64_t ThreadLocalRuntimeWrapper::beginBatch(const WorkerThreadId thread)
{
    auto& state = stateOf(thread);
    if (const auto current = generation.load(std::memory_order_acquire); current != state.generation)
    {
        const std::scoped_lock lock(activeMutex);
        state.pinned = active;
        state.generation = generation.load(std::memory_order_relaxed);
    }
    return state.pinned->setting.batchSize;
}

int8_t* ThreadLocalRuntimeWrapper::inferChunk(const WorkerThreadId thread, int8_t* input, const uint64_t records)
{
    PRECONDITION(input != nullptr, "the input tensor should not be null");
    auto& state = stateOf(thread);
    INVARIANT(state.pinned != nullptr, "Worker thread {} infers without having begun a batch", thread);
    auto& runtime = state.pinned->runtimes[thread.getRawValue() % state.pinned->runtimes.size()];
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) int8_t* from nautilus back to the runtime's std::byte*
    auto* const bytes = reinterpret_cast<std::byte*>(input);
    if (countedStatistics == nullptr)
    {
        runtime.infer(bytes);
    }
    else
    {
        const auto start = std::chrono::steady_clock::now();
        runtime.infer(bytes);
        countedStatistics->recordCall(thread, records, std::chrono::steady_clock::now() - start);
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the runtime's std::byte* as the int8_t* the statistics read
        countedStatistics->recordConfidences(thread, reinterpret_cast<const int8_t*>(runtime.getOutputData()), records);
    }
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) std::byte* to int8_t* for nautilus pointer arithmetic
    return reinterpret_cast<int8_t*>(runtime.getOutputData());
}

uint64_t ThreadLocalRuntimeWrapper::getActiveBatchSize() const
{
    return variants.activeBatchSize->load(std::memory_order_relaxed);
}

OperatorId ThreadLocalRuntimeWrapper::getOperatorId() const
{
    return variants.operatorId;
}

std::vector<uint64_t> ThreadLocalRuntimeWrapper::getCandidateBatchSizes() const
{
    return candidateBatchSizes;
}

bool ThreadLocalRuntimeWrapper::hasInt8Variant() const
{
    return variants.int8Variant.has_value();
}

std::optional<double> ThreadLocalRuntimeWrapper::getMaxConfidenceDrop() const
{
    return variants.maxConfidenceDrop;
}

InferenceSetting ThreadLocalRuntimeWrapper::getActiveSetting() const
{
    const std::scoped_lock lock(activeMutex);
    return active != nullptr ? active->setting : InferenceSetting{.batchSize = maxBatchSize, .int8 = false};
}

bool ThreadLocalRuntimeWrapper::isSwitching() const
{
    return switching.load();
}

bool ThreadLocalRuntimeWrapper::requestSetting(const InferenceSetting setting)
{
    if (!std::ranges::contains(candidateBatchSizes, setting.batchSize) || (setting.int8 && !hasInt8Variant()) || numberOfThreads == 0)
    {
        return false;
    }
    bool expected = false;
    if (!switching.compare_exchange_strong(expected, true))
    {
        return false;
    }
    if (setting == getActiveSetting())
    {
        switching.store(false);
        return true;
    }
    /// Joins the thread of the previous switch, which has finished, as `switching` was false.
    switcher = std::jthread(
        [this, setting]
        {
            try
            {
                const auto residentBefore = residentMemoryBytes();
                const auto start = std::chrono::steady_clock::now();
                auto prepared = compile(setting);
                const auto compiled = std::chrono::steady_clock::now();
                const auto residentCompiled = residentMemoryBytes();
                {
                    const std::scoped_lock lock(activeMutex);
                    /// The old set is freed when the last worker thread that picked it up begins its next batch.
                    active->onRelease
                        = [log = std::weak_ptr(switchLog), from = active->setting, to = setting, runtimes = numberOfThreads, compiled]
                    {
                        if (const auto events = log.lock())
                        {
                            events->push(
                                {.kind = InferenceSwitchEvent::Kind::Released,
                                 .from = from,
                                 .to = to,
                                 .runtimes = runtimes,
                                 .time = std::chrono::system_clock::now(),
                                 .duration
                                 = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - compiled),
                                 .residentBytesBefore = -1,
                                 .residentBytesAfter = residentMemoryBytes()});
                        }
                    };
                    switchLog->push(
                        {.kind = InferenceSwitchEvent::Kind::Swapped,
                         .from = active->setting,
                         .to = setting,
                         .runtimes = numberOfThreads,
                         .time = std::chrono::system_clock::now(),
                         .duration = std::chrono::duration_cast<std::chrono::milliseconds>(compiled - start),
                         .residentBytesBefore = residentBefore,
                         .residentBytesAfter = residentCompiled});
                    active = std::move(prepared);
                }
                generation.fetch_add(1, std::memory_order_release);
                /// Only now gather batches of the new size, which the new runtimes infer in one call.
                variants.activeBatchSize->store(setting.batchSize);
                if (statistics != nullptr)
                {
                    statistics->setActiveSetting(setting.batchSize, setting.int8);
                }
                NES_INFO(
                    "Inference operator {} switched to batch size {} and {} after {} ms",
                    variants.operatorId,
                    setting.batchSize,
                    setting.int8 ? "the int8 variant" : "the declared model",
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
            }
            catch (...)
            {
                tryLogCurrentException();
            }
            switching.store(false);
        });
    return true;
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
    batch = createBatchBuffer(bufferProvider, maxBatchSize, tupleSize);
}

void ThreadLocalRuntimeWrapper::ensureEmptyBatch(
    const WorkerThreadId thread, AbstractBufferProvider& bufferProvider, const uint64_t tupleSize)
{
    auto& batch = batches[thread.getRawValue() % batches.size()];
    if (!batch.has_value() || PagedVector::load(*batch).getTotalNumberOfRecords() > 0)
    {
        overflows[thread.getRawValue() % overflows.size()].clear();
        batch = createBatchBuffer(bufferProvider, maxBatchSize, tupleSize);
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

int8_t* getStagingTensorProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    return runtimes->getStagingTensor(thread);
}

uint64_t beginBatchProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread)
{
    return runtimes->beginBatch(thread);
}

int8_t* inferChunkProxy(ThreadLocalRuntimeWrapper* runtimes, const WorkerThreadId thread, int8_t* input, const uint64_t records)
{
    return runtimes->inferChunk(thread, input, records);
}

uint64_t activeBatchSizeProxy(ThreadLocalRuntimeWrapper* runtimes)
{
    return runtimes->getActiveBatchSize();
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
