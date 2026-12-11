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

#include <cstdint>
#include <utility>
#include <Inference/ModelTensorAccess.hpp>
#include <Inference/ThreadLocalRuntimeWrapper.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <nautilus/std/cstring.h>
#include <ExecutionContext.hpp>
#include <function.hpp>
#include <val_arith.hpp>
#include <val_ptr.hpp>

namespace NES::detail
{

/// Runs one model inference over the records of `batch`, which holds at most `batchSize` records, and hands every
/// record, extended by its model input and output, to `emit` in the order of the batch.
///
/// The model inputs are not in `batch`: the batching operator wrote them straight into their slots of `inputTensor`
/// (see ModelTensorAccess::makeBatchLayout), the n-th record of the batch into slot n. A partial batch is zero-padded,
/// so the unused slots of the input tensor do not carry inputs of an earlier batch. `loadOverflow` resolves the full
/// copies of VARSIZED inputs longer than a slot.
template <typename Emit>
void inferBatch(
    ExecutionContext& ctx,
    const nautilus::val<ThreadLocalRuntimeWrapper*>& runtimes,
    const ModelTensorAccess& tensors,
    const PagedVectorRef& batch,
    const nautilus::val<int8_t*>& inputTensor,
    const LoadOverflowFunction& loadOverflow,
    const uint64_t batchSize,
    Emit&& emit)
{
    const auto inputTupleSize = nautilus::val<uint64_t>(tensors.getInputTupleSize());
    const auto outputTupleSize = nautilus::val<uint64_t>(tensors.getOutputTupleSize());
    const auto numberOfRecords = batch.getNumberOfRecords();

    const auto capacity = nautilus::val<uint64_t>(batchSize);
    if (numberOfRecords < capacity)
    {
        nautilus::memset(inputTensor + (numberOfRecords * inputTupleSize), 0, (capacity - numberOfRecords) * inputTupleSize);
    }

    nautilus::invoke(inferWithInputProxy, runtimes, ctx.workerThreadId, inputTensor, numberOfRecords);

    const auto outputTensor = nautilus::invoke(getOutputTensorProxy, runtimes, ctx.workerThreadId);
    nautilus::val<uint64_t> slot = 0;
    for (auto it = batch.begin(); it != batch.end(); ++it)
    {
        auto record = *it;
        tensors.readInput(record, inputTensor + (slot * inputTupleSize), loadOverflow);
        tensors.readOutput(ctx, record, outputTensor + (slot * outputTupleSize));
        std::forward<Emit>(emit)(record);
        slot = slot + 1;
    }
}

}
