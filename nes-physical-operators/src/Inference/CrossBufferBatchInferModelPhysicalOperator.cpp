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

#include <Inference/CrossBufferBatchInferModelPhysicalOperator.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include <DataTypes/UnboundField.hpp>
#include <Inference/BatchInference.hpp>
#include <Inference/BatchInferenceOperatorHandler.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Inference/ThreadLocalRuntimeWrapper.hpp>
#include <Interface/NautilusBuffer.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Interface/RecordBuffer.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <Schema/Schema.hpp>
#include <CompilationContext.hpp>
#include <ErrorHandling.hpp>
#include <ExecutionContext.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>
#include <function.hpp>

namespace NES
{

namespace
{
/// The full copy of an oversized VARSIZED model input, a child of the batch buffer, kept alive while being processed.
int8_t* overflowCopyProxy(TupleBuffer* batch, const uint64_t handle)
{
    PRECONDITION(batch != nullptr, "batch buffer should not be null");
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) TupleBuffer hands out byte spans
    return reinterpret_cast<int8_t*>(
        batch->loadChildBuffer(ChildBufferIndex(static_cast<ChildBufferIndex::Underlying>(handle))).getAvailableMemoryArea<>().data());
}
}

CrossBufferBatchInferModelPhysicalOperator::CrossBufferBatchInferModelPhysicalOperator(
    CompiledModel model,
    ModelTensorAccess tensors,
    const Schema<QualifiedUnboundField, Ordered>& inputSchema,
    const size_t batchSize,
    std::shared_ptr<InferenceOperatorStatistics> statistics)
    : runtimes(std::make_shared<detail::ThreadLocalRuntimeWrapper>(std::move(model), batchSize, std::move(statistics)))
    , tensors(std::move(tensors))
    , batchLayout(this->tensors.makeBatchLayout(inputSchema))
    , batchSize(batchSize)
{
}

void CrossBufferBatchInferModelPhysicalOperator::setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const
{
    setupChild(executionCtx, compilationContext);
    nautilus::invoke(
        detail::setupRuntimesProxy, nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()), executionCtx.pipelineContext);
}

void CrossBufferBatchInferModelPhysicalOperator::open(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const
{
    executionCtx.watermarkTs = recordBuffer.getWatermarkTs();
    executionCtx.currentTs = recordBuffer.getCreatingTs();
    executionCtx.sequenceNumber = recordBuffer.getSequenceNumber();
    executionCtx.chunkNumber = recordBuffer.getChunkNumber();
    executionCtx.lastChunk = recordBuffer.isLastChunk();
    executionCtx.originId = recordBuffer.getOriginId();
    openChild(executionCtx, recordBuffer);

    if (recordBuffer.getNumRecords() != nautilus::val<uint64_t>(0))
    {
        /// The input buffer is the batch: a PagedVector of the records followed by the input tensor, which already
        /// holds the model inputs, so the model reads it in place.
        auto batchBuffer = BorrowedNautilusBuffer::from(recordBuffer.getReference());
        const PagedVectorRef batch(batchBuffer, batchLayout);
        const auto tensorOffset = BatchInferenceOperatorHandler::tensorOffset(batchSize, getSizeInBytes(batchLayout->getSchema()));
        detail::inferBatch(
            executionCtx,
            nautilus::val<detail::ThreadLocalRuntimeWrapper*>(runtimes.get()),
            tensors,
            batch,
            batchBuffer.data() + nautilus::val<uint64_t>(tensorOffset),
            [&batchBuffer](const nautilus::val<uint64_t>& handle)
            { return nautilus::invoke(overflowCopyProxy, batchBuffer.asArg(), handle); },
            batchSize,
            [&](Record& output) { executeChild(executionCtx, output); });
    }
}

std::optional<PhysicalOperator> CrossBufferBatchInferModelPhysicalOperator::getChild() const
{
    return child;
}

void CrossBufferBatchInferModelPhysicalOperator::setChild(PhysicalOperator newChild)
{
    child = std::move(newChild);
}

}
