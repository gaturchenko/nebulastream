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

#include <InferModelPhysicalOperator.hpp>

#include <memory>
#include <optional>
#include <utility>

#include <Inference/ModelTensorAccess.hpp>
#include <Inference/ThreadLocalRuntimeWrapper.hpp>
#include <Interface/Record.hpp>
#include <CompilationContext.hpp>
#include <ExecutionContext.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>
#include <PipelineExecutionContext.hpp>
#include <function.hpp>

namespace NES
{

InferModelPhysicalOperator::InferModelPhysicalOperator(
    InferenceVariants variants, ModelTensorAccess tensors, std::shared_ptr<InferenceOperatorStatistics> statistics)
    : threadLocal(std::make_shared<detail::ThreadLocalRuntimeWrapper>(std::move(variants), 1, std::move(statistics)))
    , tensors(std::move(tensors))
{
}

void InferModelPhysicalOperator::setup(ExecutionContext& executionCtx, CompilationContext& compilationContext) const
{
    setupChild(executionCtx, compilationContext);
    nautilus::invoke(
        detail::setupRuntimesProxy, nautilus::val<detail::ThreadLocalRuntimeWrapper*>(threadLocal.get()), executionCtx.pipelineContext);
}

void InferModelPhysicalOperator::execute(ExecutionContext& ctx, Record& record) const
{
    const auto runtime = nautilus::val<detail::ThreadLocalRuntimeWrapper*>(threadLocal.get());
    const auto inputBuffer = nautilus::invoke(detail::getStagingTensorProxy, runtime, ctx.workerThreadId);
    tensors.writeInput(record, inputBuffer);

    /// Unbatched inference only switches models, so the chunk is always the one record.
    [[maybe_unused]] const auto chunk = nautilus::invoke(detail::beginBatchProxy, runtime, ctx.workerThreadId);
    const auto outputBuffer
        = nautilus::invoke(detail::inferChunkProxy, runtime, ctx.workerThreadId, inputBuffer, nautilus::val<uint64_t>(1));
    tensors.readOutput(ctx, record, outputBuffer);

    executeChild(ctx, record);
}

void InferModelPhysicalOperator::terminate(ExecutionContext& executionCtx) const
{
    terminateChild(executionCtx);
}

std::optional<PhysicalOperator> InferModelPhysicalOperator::getChild() const
{
    return child;
}

void InferModelPhysicalOperator::setChild(PhysicalOperator newChild)
{
    this->child = std::move(newChild);
}

}
