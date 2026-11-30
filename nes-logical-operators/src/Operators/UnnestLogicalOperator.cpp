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

#include <Operators/UnnestLogicalOperator.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifier.hpp>
#include <Identifiers/Identifiers.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Operators/LogicalOperatorFwd.hpp>
#include <Schema/Binder.hpp>
#include <Schema/Field.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Traits/TraitSet.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/Reflection.hpp>
#include <folly/hash/Hash.h>
#include <ErrorHandling.hpp>

namespace NES
{

namespace
{
/// Validates the declared row layout and makes every row field NOT NULL.
Schema<UnqualifiedUnboundField, Ordered> normalizeRowSchema(const Schema<UnqualifiedUnboundField, Ordered>& declared)
{
    if (declared.size() == 0)
    {
        throw CannotInferSchema("UNNEST needs at least one row field");
    }
    std::vector<UnqualifiedUnboundField> fields;
    for (const auto& field : declared)
    {
        const auto& type = field.getDataType();
        if (!type.isNumeric() && !type.isType(DataType::Type::BOOLEAN) && !type.isType(DataType::Type::CHAR))
        {
            throw CannotInferSchema(
                "UNNEST row field '{}' has type {}, but row fields must have a fixed-size numeric, BOOLEAN or CHAR type",
                field.getFullyQualifiedName(),
                type);
        }
        fields.emplace_back(field.getFullyQualifiedName(), DataType{type.type, DataType::NULLABLE::NOT_NULLABLE});
    }
    auto schemaOrCollisions = Schema<UnqualifiedUnboundField, Ordered>::tryCreateCollisionFree(fields);
    if (!schemaOrCollisions.has_value())
    {
        throw CannotInferSchema(
            "UNNEST row fields have duplicate names: "
            + Schema<UnqualifiedUnboundField, Ordered>::createCollisionString(schemaOrCollisions.error()));
    }
    return std::move(schemaOrCollisions).value();
}
}

UnnestLogicalOperator::UnnestLogicalOperator(
    WeakLogicalOperator self, Identifier unnestedField, Schema<UnqualifiedUnboundField, Ordered> rowSchema)
    : ManagedByOperator(std::move(self)), unnestedField(std::move(unnestedField)), rowSchema(normalizeRowSchema(rowSchema))
{
}

UnnestLogicalOperator::UnnestLogicalOperator(
    WeakLogicalOperator self, Identifier unnestedField, Schema<UnqualifiedUnboundField, Ordered> rowSchema, LogicalOperator child)
    : ManagedByOperator(std::move(self))
    , unnestedField(std::move(unnestedField))
    , rowSchema(normalizeRowSchema(rowSchema))
    , child(std::move(child))
{
    inferLocalSchema();
}

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static) — satisfies LogicalOperatorConcept, cannot be static
std::string_view UnnestLogicalOperator::getName() const noexcept
{
    return NAME;
}

const Identifier& UnnestLogicalOperator::getUnnestedField() const
{
    return unnestedField;
}

const Schema<UnqualifiedUnboundField, Ordered>& UnnestLogicalOperator::getRowSchema() const
{
    return rowSchema;
}

size_t UnnestLogicalOperator::getRowSize() const
{
    size_t rowSize = 0;
    for (const auto& field : rowSchema)
    {
        rowSize += field.getDataType().getSizeInBytesWithoutNull();
    }
    return rowSize;
}

bool UnnestLogicalOperator::operator==(const UnnestLogicalOperator& rhs) const
{
    if (unnestedField != rhs.unnestedField || rowSchema != rhs.rowSchema || getTraitSet() != rhs.getTraitSet())
    {
        return false;
    }
    if (outputSchema.has_value() != rhs.outputSchema.has_value())
    {
        return false;
    }
    return !outputSchema.has_value() || getOutputSchema() == rhs.getOutputSchema();
}

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static) — satisfies LogicalOperatorConcept, cannot be static
std::string UnnestLogicalOperator::explain(ExplainVerbosity verbosity, OperatorId opId) const
{
    const auto rowFields = rowSchema
        | std::views::transform([](const UnqualifiedUnboundField& field)
                                { return fmt::format("{} {}", field.getFullyQualifiedName(), field.getDataType()); });
    if (verbosity == ExplainVerbosity::Debug)
    {
        return fmt::format(
            "UNNEST(opId: {}, field: {}, row: [{}], traitSet: {})",
            opId,
            unnestedField,
            fmt::join(rowFields, ", "),
            traitSet.explain(verbosity));
    }
    return fmt::format("UNNEST(field: {}, row: [{}])", unnestedField, fmt::join(rowFields, ", "));
}

std::vector<UnqualifiedUnboundField> UnnestLogicalOperator::outputFields(std::vector<UnqualifiedUnboundField> childFields) const
{
    std::erase_if(
        childFields, [this](const UnqualifiedUnboundField& field) { return Identifier(field.getFullyQualifiedName()) == unnestedField; });
    std::ranges::copy(rowSchema, std::back_inserter(childFields));
    return childFields;
}

void UnnestLogicalOperator::inferLocalSchema()
{
    PRECONDITION(child.has_value(), "Unnest requires a child for local schema inference");
    const auto childOutput = child->getOutputSchema();

    const auto field = childOutput[unnestedField];
    if (!field.has_value())
    {
        throw CannotInferSchema("UNNEST field '{}' not found in input schema", unnestedField);
    }
    if (!field->getDataType().isType(DataType::Type::VARSIZED))
    {
        throw CannotInferSchema("UNNEST field '{}' must be VARSIZED, but is {}", unnestedField, field->getDataType());
    }
    if (field->getDataType().nullable)
    {
        throw CannotInferSchema("UNNEST field '{}' must not be nullable", unnestedField);
    }

    auto outputOrCollisions = Schema<UnqualifiedUnboundField, Unordered>::tryCreateCollisionFree(
        outputFields(childOutput | RangeUnbinder{} | std::ranges::to<std::vector>()));
    if (!outputOrCollisions.has_value())
    {
        throw CannotInferSchema(
            "UNNEST output schema has name collisions between input fields and row fields: "
            + Schema<UnqualifiedUnboundField, Unordered>::createCollisionString(outputOrCollisions.error()));
    }
    outputSchema = std::move(outputOrCollisions).value();
}

UnnestLogicalOperator UnnestLogicalOperator::withInferredSchema() const
{
    PRECONDITION(child.has_value(), "Unnest requires a child");
    auto copy = *this;
    copy.child = copy.child->withInferredSchema();
    copy.inferLocalSchema();
    return copy;
}

TraitSet UnnestLogicalOperator::getTraitSet() const
{
    return traitSet;
}

UnnestLogicalOperator UnnestLogicalOperator::withTraitSet(TraitSet newTraitSet) const
{
    auto copy = *this;
    copy.traitSet = std::move(newTraitSet);
    return copy;
}

UnnestLogicalOperator UnnestLogicalOperator::withChildrenUnsafe(std::vector<LogicalOperator> newChildren) const
{
    PRECONDITION(newChildren.size() == 1, "Can only set exactly one child for Unnest, got {}", newChildren.size());
    auto copy = *this;
    copy.child = std::move(newChildren.front());
    return copy;
}

UnnestLogicalOperator UnnestLogicalOperator::withChildren(std::vector<LogicalOperator> newChildren) const
{
    PRECONDITION(newChildren.size() == 1, "Can only set exactly one child for Unnest, got {}", newChildren.size());
    auto copy = *this;
    copy.child = std::move(newChildren.front());
    copy.inferLocalSchema();
    return copy;
}

Schema<Field, Unordered> UnnestLogicalOperator::getOutputSchema() const
{
    PRECONDITION(outputSchema.has_value(), "Accessed output schema before calling schema inference");
    return NES::bindToOperator(self.lock(), outputSchema.value());
}

Schema<Field, Ordered> UnnestLogicalOperator::getOrderedOutputSchema(const ChildOutputOrderProvider orderProvider) const
{
    PRECONDITION(child.has_value(), "Unnest requires a child to derive its ordered output schema");
    auto orderedOrCollisions = Schema<UnqualifiedUnboundField, Ordered>::tryCreateCollisionFree(
        outputFields(orderProvider(child.value()) | RangeUnbinder{} | std::ranges::to<std::vector>()));
    if (!orderedOrCollisions.has_value())
    {
        throw CannotInferSchema(
            "UNNEST output schema has name collisions between input fields and row fields: "
            + Schema<UnqualifiedUnboundField, Ordered>::createCollisionString(orderedOrCollisions.error()));
    }
    return NES::bindToOperator(self.lock(), std::move(orderedOrCollisions).value());
}

std::vector<LogicalOperator> UnnestLogicalOperator::getChildren() const
{
    if (child.has_value())
    {
        return {*child};
    }
    return {};
}

LogicalOperator UnnestLogicalOperator::getChild() const
{
    PRECONDITION(child.has_value(), "Child not set when trying to retrieve child");
    return child.value();
}

Reflected Reflector<TypedLogicalOperator<UnnestLogicalOperator>>::operator()(
    const TypedLogicalOperator<UnnestLogicalOperator>& op, const ReflectionContext& context) const
{
    return context.reflect(
        detail::ReflectedUnnestLogicalOperator{
            .operatorId = op.getId(),
            .unnestedField = std::make_optional(op->getUnnestedField()),
            .rowSchema = std::make_optional(op->getRowSchema())});
}

Unreflector<TypedLogicalOperator<UnnestLogicalOperator>>::Unreflector(ContextType plan) : plan(std::move(plan))
{
}

TypedLogicalOperator<UnnestLogicalOperator>
Unreflector<TypedLogicalOperator<UnnestLogicalOperator>>::operator()(const Reflected& rfl, const ReflectionContext& context) const
{
    auto [operatorId, unnestedField, rowSchema] = context.unreflect<detail::ReflectedUnnestLogicalOperator>(rfl);
    if (!unnestedField.has_value() || !rowSchema.has_value())
    {
        throw CannotDeserialize("Failed to deserialize UnnestLogicalOperator");
    }
    auto children = plan->getChildrenFor(operatorId, context);
    if (children.size() != 1)
    {
        throw CannotDeserialize("UnnestLogicalOperator requires exactly one child, but got {}", children.size());
    }
    return TypedLogicalOperator<UnnestLogicalOperator>{unnestedField.value(), rowSchema.value(), std::move(children.at(0))};
}

}

std::size_t std::hash<NES::UnnestLogicalOperator>::operator()(const NES::UnnestLogicalOperator& op) const noexcept
{
    return folly::hash::hash_combine(op.getUnnestedField().asCanonicalString(), op.getRowSize());
}
