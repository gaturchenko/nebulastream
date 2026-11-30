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
#include <optional>
#include <vector>

#include <DataTypes/DataType.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Interface/Record.hpp>
#include <ExecutionContext.hpp>
#include <PhysicalOperator.hpp>

namespace NES
{

/// Emits one record per row of a packed VARSIZED field.
/// Each output record is a copy of the input record with the row's fields written to it.
/// The rows are read in place from the input value, only row fields are copied,
/// and other fields of the input are passed on by reference.
class UnnestPhysicalOperator final : public PhysicalOperatorConcept
{
public:
    struct RowField
    {
        QualifiedIdentifier name;
        DataType type;
        size_t offset;
    };

    UnnestPhysicalOperator(QualifiedIdentifier unnestedField, std::vector<RowField> rowFields, size_t rowSize);

    void execute(ExecutionContext& ctx, Record& record) const override;

    [[nodiscard]] std::optional<PhysicalOperator> getChild() const override;
    void setChild(PhysicalOperator child) override;

private:
    QualifiedIdentifier unnestedField;
    std::vector<RowField> rowFields;
    size_t rowSize;
    std::optional<PhysicalOperator> child;
};

}
