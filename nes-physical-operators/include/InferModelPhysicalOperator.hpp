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
#include <string>
#include <vector>

#include <Inference/InferenceVariants.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Interface/Record.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>

#include <Identifiers/QualifiedIdentifier.hpp>
#include <CompilationContext.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>

namespace NES
{

namespace detail
{
class ThreadLocalRuntimeWrapper;
}

/// @brief Physical operator that runs model inference on each record.
class InferModelPhysicalOperator final : public PhysicalOperatorConcept
{
public:
    /// Counts the model calls in `statistics`, if given, and the worker collects runtime statistics.
    InferModelPhysicalOperator(
        InferenceVariants variants, ModelTensorAccess tensors, std::shared_ptr<InferenceOperatorStatistics> statistics = nullptr);

    void setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const override;
    void execute(ExecutionContext& ctx, Record& record) const override;
    void terminate(ExecutionContext& executionCtx) const override;

    [[nodiscard]] std::optional<PhysicalOperator> getChild() const override;
    void setChild(PhysicalOperator child) override;

private:
    /// shared_ptr to keep `PhysicalOperator` copyable (its type-erasure returns the concrete
    /// op by value) while giving us a stable address we can pass into `nautilus::invoke`.
    std::shared_ptr<detail::ThreadLocalRuntimeWrapper> threadLocal;
    ModelTensorAccess tensors;
    std::optional<PhysicalOperator> child;
};

}
