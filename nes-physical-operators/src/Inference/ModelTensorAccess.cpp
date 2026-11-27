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

#include <Inference/ModelTensorAccess.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <utility>
#include <vector>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <DataTypes/VarVal.hpp>
#include <DataTypes/VariableSizedData.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Interface/Record.hpp>
#include <Schema/Schema.hpp>
#include <nautilus/std/cstring.h>
#include <Arena.hpp>
#include <ErrorHandling.hpp>
#include <ExecutionContext.hpp>
#include <static.hpp>
#include <val_arith.hpp>
#include <val_ptr.hpp>

namespace NES
{

namespace
{
/// Hidden fields of a batch record. The `$` keeps them apart from the fields of a query, which the SQL parser does not
/// allow to start with one unless quoted, and makeBatchLayout rejects a schema that still uses one of them.
const QualifiedIdentifier& inputSizeField()
{
    static const auto field = QualifiedIdentifier::parse("$NES_INFER_INPUT_SIZE");
    return field;
}

const QualifiedIdentifier& inputOverflowField()
{
    static const auto field = QualifiedIdentifier::parse("$NES_INFER_INPUT_OVERFLOW");
    return field;
}

const QualifiedIdentifier& placeholderField()
{
    static const auto field = QualifiedIdentifier::parse("$NES_INFER_PLACEHOLDER");
    return field;
}

const DataType floatType{DataType::Type::FLOAT32, DataType::NULLABLE::NOT_NULLABLE};
}

ModelTensorAccess::ModelTensorAccess(
    std::vector<QualifiedIdentifier> inputFieldNames,
    std::vector<QualifiedIdentifier> outputFieldNames,
    const bool varsizedInput,
    const bool varsizedOutput,
    const size_t inputTupleSize,
    const size_t outputTupleSize)
    : inputFieldNames(std::move(inputFieldNames))
    , outputFieldNames(std::move(outputFieldNames))
    , varsizedInput(varsizedInput)
    , varsizedOutput(varsizedOutput)
    , inputTupleSize(inputTupleSize)
    , outputTupleSize(outputTupleSize)
{
}

void ModelTensorAccess::writeInput(const Record& record, const nautilus::val<int8_t*>& inputSlot) const
{
    if (varsizedInput)
    {
        const auto& value = record.read(inputFieldNames.at(0));
        auto varSized = value.getRawValueAs<VariableSizedData>();
        const auto slotSize = nautilus::val<uint64_t>(inputTupleSize);
        nautilus::val<uint64_t> bytesToCopy = varSized.getSize();
        if (bytesToCopy > slotSize)
        {
            bytesToCopy = slotSize;
        }
        nautilus::memcpy(inputSlot, varSized.getContent(), bytesToCopy);
        if (bytesToCopy < slotSize)
        {
            nautilus::memset(inputSlot + bytesToCopy, 0, slotSize - bytesToCopy);
        }
        return;
    }

    for (nautilus::static_val<size_t> i = 0; i < inputFieldNames.size(); ++i)
    {
        const auto value = record.read(inputFieldNames.at(nautilus::static_val<int>(i)));
        const auto memPos = inputSlot + nautilus::val<uint64_t>(i * sizeof(float));
        value.writeToMemory(memPos);
    }
}

std::shared_ptr<PagedVectorTupleLayout> ModelTensorAccess::makeBatchLayout(const Schema<QualifiedUnboundField, Ordered>& inputSchema) const
{
    std::vector<QualifiedUnboundField> fields;
    for (const auto& field : inputSchema)
    {
        const auto& name = field.getFullyQualifiedName();
        if (name == inputSizeField() || name == inputOverflowField() || name == placeholderField())
        {
            throw CannotInferSchema("Field name '{}' is reserved for batched inference", name);
        }
        if (!std::ranges::contains(inputFieldNames, name))
        {
            fields.push_back(field);
        }
    }
    if (varsizedInput)
    {
        fields.emplace_back(inputSizeField(), DataType{DataType::Type::UINT64, DataType::NULLABLE::NOT_NULLABLE});
        fields.emplace_back(inputOverflowField(), DataType{DataType::Type::UINT64, DataType::NULLABLE::NOT_NULLABLE});
    }
    if (fields.empty())
    {
        /// Never written: writing a record skips the fields it does not have.
        fields.emplace_back(placeholderField(), DataType{DataType::Type::UINT8, DataType::NULLABLE::NOT_NULLABLE});
    }
    return std::make_shared<DefaultPagedVectorTupleLayout>(fields | std::ranges::to<Schema<QualifiedUnboundField, Ordered>>());
}

void ModelTensorAccess::writeBatchExtras(Record& record, const StoreOverflowFunction& storeOverflow) const
{
    if (!varsizedInput)
    {
        return;
    }
    const auto input = record.read(inputFieldNames.at(0)).getRawValueAs<VariableSizedData>();
    const auto size = input.getSize();
    /// A value that fits its slot is restored from the tensor. Only a longer one, which the tensor holds truncated,
    /// is copied in full to the operator's overflow storage. The handle is meaningless for all others.
    nautilus::val<uint64_t> overflowHandle = 0;
    if (size > nautilus::val<uint64_t>(inputTupleSize))
    {
        overflowHandle = storeOverflow(input.getContent(), size);
    }
    record.write(inputSizeField(), VarVal(size));
    record.write(inputOverflowField(), VarVal(overflowHandle));
}

void ModelTensorAccess::readInput(Record& record, const nautilus::val<int8_t*>& inputSlot, const LoadOverflowFunction& loadOverflow) const
{
    if (varsizedInput)
    {
        const auto size = record.read(inputSizeField()).getRawValueAs<nautilus::val<uint64_t>>();
        nautilus::val<int8_t*> content = inputSlot;
        if (size > nautilus::val<uint64_t>(inputTupleSize))
        {
            content = loadOverflow(record.read(inputOverflowField()).getRawValueAs<nautilus::val<uint64_t>>());
        }
        record.write(inputFieldNames.at(0), VarVal(VariableSizedData(content, size)));
        return;
    }

    for (nautilus::static_val<size_t> i = 0; i < inputFieldNames.size(); ++i)
    {
        const auto memPos = inputSlot + nautilus::val<uint64_t>(i * sizeof(float));
        record.write(inputFieldNames.at(i), VarVal::readNonNullableVarValFromMemory(memPos, floatType));
    }
}

void ModelTensorAccess::readOutput(ExecutionContext& ctx, Record& record, const nautilus::val<int8_t*>& outputSlot) const
{
    if (varsizedOutput)
    {
        const auto outputSizeBytes = nautilus::val<uint64_t>(outputTupleSize);
        auto output = ctx.pipelineMemoryProvider.arena.allocateVariableSizedData(outputSizeBytes);
        nautilus::memcpy(output.getContent(), outputSlot, outputSizeBytes);
        record.write(outputFieldNames.at(0), VarVal(output));
        return;
    }

    for (nautilus::static_val<size_t> i = 0; i < outputFieldNames.size(); ++i)
    {
        const auto memPos = outputSlot + nautilus::val<uint64_t>(i * sizeof(float));
        const auto result = VarVal::readNonNullableVarValFromMemory(memPos, floatType);
        record.write(outputFieldNames.at(i), result);
    }
}

}
