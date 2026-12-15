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

/// First operator of the cross-buffer batched inference pipeline. Each input buffer carries one batch emitted by the
/// BatchInferenceOperatorHandler as its only child, or no child if it only carries a watermark. Runs one inference
/// over the batch and passes its records, extended by the model output, to the rest of the pipeline.
class CrossBufferBatchInferModelPhysicalOperator final : public PhysicalOperatorConcept
{
public:
    /// Counts the model calls in `statistics`, if given, and the worker collects runtime statistics.
    CrossBufferBatchInferModelPhysicalOperator(
        InferenceVariants variants,
        ModelTensorAccess tensors,
        const Schema<QualifiedUnboundField, Ordered>& inputSchema,
        size_t batchSize,
        std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr);

    void setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const override;
    void open(ExecutionContext& executionCtx, RecordBuffer& recordBuffer) const override;

    [[nodiscard]] std::optional<PhysicalOperator> getChild() const override;
    void setChild(PhysicalOperator child) override;

private:
    /// shared_ptr to keep `PhysicalOperator` copyable while giving a stable address for `nautilus::invoke`.
    std::shared_ptr<detail::ThreadLocalRuntimeWrapper> runtimes;
    ModelTensorAccess tensors;
    std::shared_ptr<PagedVectorTupleLayout> batchLayout;
    size_t batchSize;
    std::optional<PhysicalOperator> child;
};

}
