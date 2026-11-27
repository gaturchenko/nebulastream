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

#include <memory>
#include <optional>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifiers.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Interface/RecordBuffer.hpp>
#include <Schema/Schema.hpp>
#include <CompilationContext.hpp>
#include <ExecutionContext.hpp>
#include <PhysicalOperator.hpp>

namespace NES
{

/// Last operator of the pipeline that feeds cross-buffer batched inference. Appends every record to the batch that
/// the BatchInferenceOperatorHandler is gathering, and reports every closed input buffer to the handler, which emits
/// full batches and watermark updates to the inference pipeline.
class CrossBufferBatchingPhysicalOperator final : public PhysicalOperatorConcept
{
public:
    /// `inputSchema` is the schema of the records that enter the operator. The batch stores them without their model
    /// input, which is written straight into the batch's input tensor (see ModelTensorAccess::makeBatchLayout).
    CrossBufferBatchingPhysicalOperator(
        OperatorHandlerId operatorHandlerId, ModelTensorAccess tensors, const Schema<QualifiedUnboundField, Ordered>& inputSchema);

    /// Sets the handler up for the pipeline's worker threads.
    void setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const override;

    void open(ExecutionContext&, RecordBuffer&) const override { }

    void execute(ExecutionContext& executionCtx, Record& record) const override;
    void close(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const override;
    void terminate(ExecutionContext& executionCtx) const override;

    [[nodiscard]] std::optional<PhysicalOperator> getChild() const override;
    void setChild(PhysicalOperator child) override;

private:
    OperatorHandlerId operatorHandlerId;
    ModelTensorAccess tensors;
    std::shared_ptr<PagedVectorTupleLayout> batchLayout;
    std::optional<PhysicalOperator> child;
};

}
