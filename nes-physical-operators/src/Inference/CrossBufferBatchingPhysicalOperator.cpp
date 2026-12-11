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

#include <Inference/CrossBufferBatchingPhysicalOperator.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifiers.hpp>
#include <Inference/BatchInferenceOperatorHandler.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Interface/RecordBuffer.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/Execution/OperatorHandler.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <Schema/Schema.hpp>
#include <Sequencing/SequenceData.hpp>
#include <Time/Timestamp.hpp>
#include <CompilationContext.hpp>
#include <ErrorHandling.hpp>
#include <ExecutionContext.hpp>
#include <PhysicalOperator.hpp>
#include <PipelineExecutionContext.hpp>
#include <function.hpp>

namespace NES
{

namespace
{

BatchInferenceOperatorHandler* asBatchHandler(OperatorHandler* handler)
{
    PRECONDITION(handler != nullptr, "operator handler should not be null");
    auto* batchHandler = dynamic_cast<BatchInferenceOperatorHandler*>(handler);
    PRECONDITION(batchHandler != nullptr, "operator handler should be a BatchInferenceOperatorHandler");
    return batchHandler;
}

void setupProxy(OperatorHandler* handler, PipelineExecutionContext* pipelineCtx)
{
    PRECONDITION(pipelineCtx != nullptr, "pipeline execution context should not be null");
    asBatchHandler(handler)->setup(pipelineCtx->getNumberOfWorkerThreads());
}

int8_t* reserveRecordProxy(OperatorHandler* handler, const WorkerThreadId worker, AbstractBufferProvider* bufferProvider)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    return asBatchHandler(handler)->reserveRecord(worker, *bufferProvider);
}

int8_t* allocateVarSizedProxy(
    OperatorHandler* handler, const WorkerThreadId worker, AbstractBufferProvider* bufferProvider, int8_t* fieldSlot, const uint64_t size)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    PRECONDITION(fieldSlot != nullptr, "var-sized field slot should not be null");
    return asBatchHandler(handler)->allocateVarSized(worker, *bufferProvider, fieldSlot, size);
}

uint64_t storeOverflowProxy(
    OperatorHandler* handler,
    const WorkerThreadId worker,
    AbstractBufferProvider* bufferProvider,
    const int8_t* content,
    const uint64_t size)
{
    PRECONDITION(bufferProvider != nullptr, "buffer provider should not be null");
    return asBatchHandler(handler)->storeOverflow(worker, *bufferProvider, content, size);
}

int8_t* reservedTensorSlotProxy(OperatorHandler* handler, const WorkerThreadId worker)
{
    return asBatchHandler(handler)->reservedTensorSlot(worker);
}

void commitRecordProxy(
    OperatorHandler* handler, const WorkerThreadId worker, PipelineExecutionContext* pipelineCtx, const Timestamp creationTimestamp)
{
    asBatchHandler(handler)->commitRecord(worker, *pipelineCtx, creationTimestamp);
}

void finishInputBufferProxy(
    OperatorHandler* handler,
    PipelineExecutionContext* pipelineCtx,
    const Timestamp watermark,
    const SequenceNumber sequenceNumber,
    const ChunkNumber chunkNumber,
    const bool lastChunk,
    const OriginId originId)
{
    asBatchHandler(handler)->finishInputBuffer(watermark, SequenceData(sequenceNumber, chunkNumber, lastChunk), originId, *pipelineCtx);
}

void flushProxy(OperatorHandler* handler, PipelineExecutionContext* pipelineCtx)
{
    asBatchHandler(handler)->flush(*pipelineCtx);
}

}

CrossBufferBatchingPhysicalOperator::CrossBufferBatchingPhysicalOperator(
    const OperatorHandlerId operatorHandlerId, ModelTensorAccess tensors, const Schema<QualifiedUnboundField, Ordered>& inputSchema)
    : operatorHandlerId(operatorHandlerId), tensors(std::move(tensors)), batchLayout(this->tensors.makeBatchLayout(inputSchema))
{
}

void CrossBufferBatchingPhysicalOperator::setup(ExecutionContext& executionCtx, CompilationContext&) const
{
    /// The last operator of its pipeline, so there is no child to set up.
    nautilus::invoke(setupProxy, executionCtx.getGlobalOperatorHandler(operatorHandlerId), executionCtx.pipelineContext);
}

void CrossBufferBatchingPhysicalOperator::execute(ExecutionContext& executionCtx, Record& record) const
{
    /// The record is written into its reserved slot without holding the handler's lock, which a record normally does
    /// not take at all (see BatchInferenceOperatorHandler). Its model input goes straight into its slot of
    /// the batch's input tensor, the other fields into the batch.
    const auto handler = executionCtx.getGlobalOperatorHandler(operatorHandlerId);
    const auto worker = executionCtx.workerThreadId;
    const auto bufferProvider = executionCtx.pipelineMemoryProvider.bufferProvider;
    const auto recordAddress = nautilus::invoke(reserveRecordProxy, handler, worker, bufferProvider);
    tensors.writeInput(record, nautilus::invoke(reservedTensorSlotProxy, handler, worker));
    tensors.writeBatchExtras(
        record,
        [handler, worker, bufferProvider](const nautilus::val<int8_t*>& content, const nautilus::val<uint64_t>& size)
        { return nautilus::invoke(storeOverflowProxy, handler, worker, bufferProvider, content, size); });
    batchLayout->writeRecord(
        record,
        recordAddress,
        [handler, worker, bufferProvider](const nautilus::val<int8_t*>& fieldSlot, const nautilus::val<uint64_t>& size)
        { return nautilus::invoke(allocateVarSizedProxy, handler, worker, bufferProvider, fieldSlot, size); });
    nautilus::invoke(commitRecordProxy, handler, worker, executionCtx.pipelineContext, executionCtx.currentTs);
}

void CrossBufferBatchingPhysicalOperator::close(ExecutionContext& executionCtx, RecordBuffer&) const
{
    nautilus::invoke(
        finishInputBufferProxy,
        executionCtx.getGlobalOperatorHandler(operatorHandlerId),
        executionCtx.pipelineContext,
        executionCtx.watermarkTs,
        executionCtx.sequenceNumber,
        executionCtx.chunkNumber,
        executionCtx.lastChunk,
        executionCtx.originId);
}

void CrossBufferBatchingPhysicalOperator::terminate(ExecutionContext& executionCtx) const
{
    nautilus::invoke(flushProxy, executionCtx.getGlobalOperatorHandler(operatorHandlerId), executionCtx.pipelineContext);
}

std::optional<PhysicalOperator> CrossBufferBatchingPhysicalOperator::getChild() const
{
    return child;
}

void CrossBufferBatchingPhysicalOperator::setChild(PhysicalOperator newChild)
{
    child = std::move(newChild);
}

}
