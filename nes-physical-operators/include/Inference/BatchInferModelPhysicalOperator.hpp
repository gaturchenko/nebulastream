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
#include <memory>
#include <optional>
#include <DataTypes/UnboundField.hpp>
#include <Inference/InferenceVariants.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Interface/RecordBuffer.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <Schema/Schema.hpp>
#include <CompilationContext.hpp>
#include <ExecutionContext.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>

namespace NES
{

namespace detail
{
class ThreadLocalRuntimeWrapper;
}

/// Runs model inference over batches of records gathered from one input buffer (intra-buffer batching). A batch holds at
/// most `batchSize` records, or fewer if an adaptive optimizer runs the operator with a smaller batch size.
/// Each worker thread gathers its records in a thread-local batch. A full batch is inferred right away, while the records
/// left when the buffer closes form a smaller, zero-padded batch. The records leave the operator in input order and
/// within the task of their input buffer, so sequence numbers and watermarks of the input stay valid.
class BatchInferModelPhysicalOperator final : public PhysicalOperatorConcept
{
public:
    /// `inputSchema` is the schema of the records that enter the operator. The batch stores them without their model
    /// input, which is written straight into the input tensor (see ModelTensorAccess::makeBatchLayout).
    /// Counts the model calls in `statistics`, if given and the worker collects runtime statistics.
    BatchInferModelPhysicalOperator(
        InferenceVariants variants,
        ModelTensorAccess tensors,
        const Schema<QualifiedUnboundField, Ordered>& inputSchema,
        size_t batchSize,
        std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr);

    void setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const override;
    void open(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const override;
    void execute(ExecutionContext& ctx, Record& record) const override;
    void close(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const override;
    void terminate(ExecutionContext& executionCtx) const override;

    [[nodiscard]] std::optional<PhysicalOperator> getChild() const override;
    void setChild(PhysicalOperator child) override;

private:
    /// Infers the batch of the calling worker thread, emits its records and starts a new batch.
    void flushBatch(ExecutionContext& ctx) const;
    [[nodiscard]] PagedVectorRef currentBatch(ExecutionContext& ctx) const;

    /// shared_ptr to keep `PhysicalOperator` copyable while giving a stable address for `nautilus::invoke`.
    std::shared_ptr<detail::ThreadLocalRuntimeWrapper> runtimes;
    ModelTensorAccess tensors;
    std::shared_ptr<PagedVectorTupleLayout> batchLayout;
    std::optional<PhysicalOperator> child;
};

}
