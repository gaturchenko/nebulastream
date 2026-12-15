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

/// Runs the model over the records of `batch` and hands every record, extended by its model input and output, to `emit`
/// in the order of the batch.
///
/// The model inputs are not in `batch`: the batching operator wrote them straight into their slots of `inputTensor`,
/// the n-th record of the batch into slot n. The tensor has a slot for each record of the largest batch.
/// The batch is inferred in chunks of the batch size of the runtimes the worker picks up, which divides the largest batch,
/// so a batch gathered under another batch size is still inferred correctly. The last chunk is zero-padded, so the unused slots
/// do not carry inputs of an earlier batch. `loadOverflow` resolves the full copies of VARSIZED inputs longer than a slot.
template <typename Emit>
void inferBatch(
    ExecutionContext& ctx,
    const nautilus::val<ThreadLocalRuntimeWrapper*>& runtimes,
    const ModelTensorAccess& tensors,
    const PagedVectorRef& batch,
    const nautilus::val<int8_t*>& inputTensor,
    const LoadOverflowFunction& loadOverflow,
    Emit&& emit)
{
    const auto inputTupleSize = nautilus::val<uint64_t>(tensors.getInputTupleSize());
    const auto outputTupleSize = nautilus::val<uint64_t>(tensors.getOutputTupleSize());
    const auto numberOfRecords = batch.getNumberOfRecords();
    const auto chunkSize = nautilus::invoke(beginBatchProxy, runtimes, ctx.workerThreadId);

    nautilus::val<uint64_t> slot = 0;
    nautilus::val<uint64_t> chunkStart = 0;
    nautilus::val<uint64_t> chunkEnd = 0;
    nautilus::val<int8_t*> outputTensor = inputTensor;
    for (auto it = batch.begin(); it != batch.end(); ++it)
    {
        if (slot == chunkEnd)
        {
            chunkStart = slot;
            nautilus::val<uint64_t> records = numberOfRecords - slot;
            if (records > chunkSize)
            {
                records = chunkSize;
            }
            if (records < chunkSize)
            {
                nautilus::memset(inputTensor + ((slot + records) * inputTupleSize), 0, (chunkSize - records) * inputTupleSize);
            }
            outputTensor = nautilus::invoke(inferChunkProxy, runtimes, ctx.workerThreadId, inputTensor + (slot * inputTupleSize), records);
            chunkEnd = slot + records;
        }
        auto record = *it;
        tensors.readInput(record, inputTensor + (slot * inputTupleSize), loadOverflow);
        tensors.readOutput(ctx, record, outputTensor + ((slot - chunkStart) * outputTupleSize));
        std::forward<Emit>(emit)(record);
        slot = slot + 1;
    }
}

}
