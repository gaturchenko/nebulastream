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

#include <UnnestPhysicalOperator.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <DataTypes/VarVal.hpp>
#include <DataTypes/VariableSizedData.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Interface/Record.hpp>
#include <ErrorHandling.hpp>
#include <ExecutionContext.hpp>
#include <PhysicalOperator.hpp>
#include <static.hpp>
#include <val_arith.hpp>
#include <val_ptr.hpp>

namespace NES
{

UnnestPhysicalOperator::UnnestPhysicalOperator(QualifiedIdentifier unnestedField, std::vector<RowField> rowFields, const size_t rowSize)
    : unnestedField(std::move(unnestedField)), rowFields(std::move(rowFields)), rowSize(rowSize)
{
    PRECONDITION(rowSize > 0, "An UNNEST row must not be empty");
}

void UnnestPhysicalOperator::execute(ExecutionContext& ctx, Record& record) const
{
    const auto array = record.read(unnestedField).getRawValueAs<VariableSizedData>();
    const auto rows = array.getSize() / nautilus::val<uint64_t>(rowSize);
    const auto content = array.getContent();
    for (nautilus::val<uint64_t> row = 0; row < rows; row = row + nautilus::val<uint64_t>(1))
    {
        const auto rowStart = content + row * nautilus::val<uint64_t>(rowSize);
        Record output = record;
        for (nautilus::static_val<size_t> i = 0; i < rowFields.size(); ++i)
        {
            const auto& field = rowFields[i];
            output.write(field.name, VarVal::readNonNullableVarValFromMemory(rowStart + nautilus::val<uint64_t>(field.offset), field.type));
        }
        executeChild(ctx, output);
    }
}

std::optional<PhysicalOperator> UnnestPhysicalOperator::getChild() const
{
    return child;
}

void UnnestPhysicalOperator::setChild(PhysicalOperator newChild)
{
    child = std::move(newChild);
}

}
