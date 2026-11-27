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
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Schema/Schema.hpp>
#include <ExecutionContext.hpp>
#include <val_ptr.hpp>

namespace NES
{

/// Stores the full value of a VARSIZED model input that is longer than its tensor slot, `size` bytes at `content`, in
/// storage the batching operator owns, and returns a handle to it.
using StoreOverflowFunction = std::function<nautilus::val<uint64_t>(nautilus::val<int8_t*> content, nautilus::val<uint64_t> size)>;
/// Returns the address of the value stored under `handle` by the matching StoreOverflowFunction.
using LoadOverflowFunction = std::function<nautilus::val<int8_t*>(nautilus::val<uint64_t> handle)>;

/// Moves the model input of a record into an inference input tensor and the model output back into the record.
/// A tensor slot holds one tuple: `inputTupleSize` bytes on the input side and `outputTupleSize` bytes on the output
/// side. A batch of n tuples occupies n consecutive slots.
class ModelTensorAccess
{
public:
    ModelTensorAccess(
        std::vector<QualifiedIdentifier> inputFieldNames,
        std::vector<QualifiedIdentifier> outputFieldNames,
        bool varsizedInput,
        bool varsizedOutput,
        size_t inputTupleSize,
        size_t outputTupleSize);

    /// Writes the model input of `record` into `inputSlot`. A VARSIZED input longer than a slot is truncated, a shorter
    /// one is zero-padded, so a slot never carries stale bytes of an earlier tuple into the model.
    void writeInput(const Record& record, const nautilus::val<int8_t*>& inputSlot) const;

    /// Batched inference writes the model input of a record straight into its tensor slot and keeps only the other
    /// fields in the batch. This builds the layout of such a batch record from `inputSchema`, the schema of the records
    /// that enter the operator: every field except the model inputs, plus the hidden fields `writeBatchExtras` sets.
    /// A layout that would be empty gets a one-byte placeholder, as a PagedVector needs a tuple size above zero.
    [[nodiscard]] std::shared_ptr<PagedVectorTupleLayout> makeBatchLayout(const Schema<QualifiedUnboundField, Ordered>& inputSchema) const;

    /// Writes the hidden fields of the batch record that `readInput` needs to restore the model input of `record`
    /// exactly. A VARSIZED input stores its length, and, if it is longer than a slot and thus truncated in the tensor,
    /// a handle to a full copy that `storeOverflow` keeps outside the batch. Call after `writeInput` and before the
    /// record is written to the batch.
    void writeBatchExtras(Record& record, const StoreOverflowFunction& storeOverflow) const;

    /// Restores the model input fields of the batch record `record` from its tensor slot `inputSlot`, so the record
    /// leaves the operator with all of its input fields. A VARSIZED input points into the slot, or, if it was longer
    /// than a slot, into the full copy `loadOverflow` returns.
    void readInput(Record& record, const nautilus::val<int8_t*>& inputSlot, const LoadOverflowFunction& loadOverflow) const;

    /// Reads the model output in `outputSlot` and writes it to the output fields of `record`.
    void readOutput(ExecutionContext& ctx, Record& record, const nautilus::val<int8_t*>& outputSlot) const;

    [[nodiscard]] size_t getInputTupleSize() const { return inputTupleSize; }

    [[nodiscard]] size_t getOutputTupleSize() const { return outputTupleSize; }

private:
    std::vector<QualifiedIdentifier> inputFieldNames;
    std::vector<QualifiedIdentifier> outputFieldNames;
    bool varsizedInput;
    bool varsizedOutput;
    size_t inputTupleSize;
    size_t outputTupleSize;
};

}
