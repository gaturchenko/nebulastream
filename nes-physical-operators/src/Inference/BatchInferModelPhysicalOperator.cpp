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

#include <Inference/BatchInferModelPhysicalOperator.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include <DataTypes/UnboundField.hpp>
#include <DataTypes/UnboundSchema.hpp>
#include <Inference/BatchInference.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Inference/ThreadLocalRuntimeWrapper.hpp>
#include <Interface/NautilusBuffer.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Interface/RecordBuffer.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <Schema/Schema.hpp>
#include <CompilationContext.hpp>
#include <ExecutionContext.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>
#include <function.hpp>
#include <val_arith.hpp>

namespace NES
{

BatchInferModelPhysicalOperator::BatchInferModelPhysicalOperator(
    InferenceVariants variants,
    ModelTensorAccess tensors,
    const Schema<QualifiedUnboundField, Ordered>& inputSchema,
    const size_t batchSize,
    std::shared_ptr<InferenceOperatorStatistics> statistics)
    : runtimes(std::make_shared<detail::ThreadLocalRuntimeWrapper>(std::move(variants), batchSize, std::move(statistics)))
    , tensors(std::move(tensors))
    , batchLayout(this->tensors.makeBatchLayout(inputSchema))
{
}

void BatchInferModelPhysicalOperator::setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const
{
    setupChild(executionCtx, compilationContext);
    nautilus::invoke(
        detail::setupRuntimesProxy, nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()), executionCtx.pipelineContext);
}

PagedVectorRef BatchInferModelPhysicalOperator::currentBatch(ExecutionContext& ctx) const
{
    const auto batchBuffer
        = nautilus::invoke(detail::getBatchProxy, nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()), ctx.workerThreadId);
    return PagedVectorRef(BorrowedNautilusBuffer::from(batchBuffer), batchLayout);
}

void BatchInferModelPhysicalOperator::open(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const
{
    openChild(executionCtx, recordBuffer);
    nautilus::invoke(
        detail::ensureEmptyBatchProxy,
        nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()),
        executionCtx.workerThreadId,
        executionCtx.pipelineMemoryProvider.bufferProvider,
        nautilus::val<uint64_t>(getSizeInBytes(batchLayout->getSchema())));
}

void BatchInferModelPhysicalOperator::execute(ExecutionContext& ctx, Record& record) const
{
    /// The model input goes straight into its slot of the worker's input tensor, the other fields into the batch.
    /// A VARSIZED input longer than its slot is also copied in full to the worker's overflow storage.
    auto batch = currentBatch(ctx);
    const auto runtimesRef = nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get());
    const auto worker = ctx.workerThreadId;
    const auto bufferProvider = ctx.pipelineMemoryProvider.bufferProvider;
    const auto inputTensor = nautilus::invoke(detail::getStagingTensorProxy, runtimesRef, worker);
    const auto slot = batch.getNumberOfRecords();
    tensors.writeInput(record, inputTensor + (slot * nautilus::val<uint64_t>(tensors.getInputTupleSize())));
    tensors.writeBatchExtras(
        record,
        [runtimesRef, worker, bufferProvider](const nautilus::val<int8_t*>& content, const nautilus::val<uint64_t>& size)
        { return nautilus::invoke(detail::storeOverflowProxy, runtimesRef, worker, bufferProvider, content, size); });
    batch.pushBack(record, ctx.pipelineMemoryProvider.bufferProvider);
    /// The batch size may shrink while a batch is gathered, so a batch that reached it is flushed at once.
    if (batch.getNumberOfRecords() >= nautilus::invoke(detail::activeBatchSizeProxy, runtimesRef))
    {
        flushBatch(ctx);
    }
}

void BatchInferModelPhysicalOperator::flushBatch(ExecutionContext& ctx) const
{
    const auto runtimesRef = nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get());
    const auto worker = ctx.workerThreadId;
    const auto inputTensor = nautilus::invoke(detail::getStagingTensorProxy, runtimesRef, worker);
    detail::inferBatch(
        ctx,
        runtimesRef,
        tensors,
        currentBatch(ctx),
        inputTensor,
        [runtimesRef, worker](const nautilus::val<uint64_t>& handle)
        { return nautilus::invoke(detail::loadOverflowProxy, runtimesRef, worker, handle); },
        [&](Record& output) { executeChild(ctx, output); });
    nautilus::invoke(
        detail::resetBatchProxy,
        runtimesRef,
        ctx.workerThreadId,
        ctx.pipelineMemoryProvider.bufferProvider,
        nautilus::val<uint64_t>(getSizeInBytes(batchLayout->getSchema())));
}

void BatchInferModelPhysicalOperator::close(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const
{
    if (currentBatch(executionCtx).getNumberOfRecords() != nautilus::val<uint64_t>(0))
    {
        flushBatch(executionCtx);
    }
    closeChild(executionCtx, recordBuffer);
}

void BatchInferModelPhysicalOperator::terminate(ExecutionContext& executionCtx) const
{
    nautilus::invoke(detail::releaseBatchesProxy, nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()));
    terminateChild(executionCtx);
}

std::optional<PhysicalOperator> BatchInferModelPhysicalOperator::getChild() const
{
    return child;
}

void BatchInferModelPhysicalOperator::setChild(PhysicalOperator newChild)
{
    child = std::move(newChild);
}

}
