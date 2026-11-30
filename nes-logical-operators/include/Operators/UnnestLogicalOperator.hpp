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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifier.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Operators/LogicalOperatorFwd.hpp>
#include <Operators/Reorderer.hpp>
#include <Schema/Field.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Serialization/ReflectedOperator.hpp>
#include <Traits/TraitSet.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/Reflection.hpp>

namespace NES
{

/// Table function that turns one input record into one output record per row of a packed array.
///
/// The unnested field is a VARSIZED value that holds rows back to back, each laid out as `rowSchema`: fixed-size fields,
/// in declaration order, without padding, in the machine's byte order. A model's VARSIZED output tensor of shape [K, F]
/// is such an array (F FLOAT32 fields per row). Each complete row becomes an output record that carries the input
/// record's other fields plus the row's fields. The unnested field itself is not part of the output.
///
/// The row fields are always NOT NULL regardless of declaration.
class UnnestLogicalOperator : public Reorderer, public ManagedByOperator
{
public:
    UnnestLogicalOperator(WeakLogicalOperator self, Identifier unnestedField, Schema<UnqualifiedUnboundField, Ordered> rowSchema);
    UnnestLogicalOperator(
        WeakLogicalOperator self, Identifier unnestedField, Schema<UnqualifiedUnboundField, Ordered> rowSchema, LogicalOperator child);

    [[nodiscard]] const Identifier& getUnnestedField() const;
    [[nodiscard]] const Schema<UnqualifiedUnboundField, Ordered>& getRowSchema() const;
    /// Size of one row in bytes, the sum of the row fields' sizes.
    [[nodiscard]] size_t getRowSize() const;

    [[nodiscard]] bool operator==(const UnnestLogicalOperator& rhs) const;

    [[nodiscard]] UnnestLogicalOperator withTraitSet(TraitSet traitSet) const;
    [[nodiscard]] TraitSet getTraitSet() const;

    [[nodiscard]] UnnestLogicalOperator withChildrenUnsafe(std::vector<LogicalOperator> children) const;
    [[nodiscard]] UnnestLogicalOperator withChildren(std::vector<LogicalOperator> children) const;
    [[nodiscard]] std::vector<LogicalOperator> getChildren() const;
    [[nodiscard]] LogicalOperator getChild() const;

    [[nodiscard]] Schema<Field, Unordered> getOutputSchema() const;

    /// NOLINTNEXTLINE(readability-convert-member-functions-to-static) — satisfies LogicalOperatorConcept, cannot be static
    [[nodiscard]] std::string explain(ExplainVerbosity verbosity, OperatorId opId) const;
    /// NOLINTNEXTLINE(readability-convert-member-functions-to-static) — satisfies LogicalOperatorConcept, cannot be static
    [[nodiscard]] std::string_view getName() const noexcept;

    [[nodiscard]] UnnestLogicalOperator withInferredSchema() const;

    [[nodiscard]] Schema<Field, Ordered> getOrderedOutputSchema(ChildOutputOrderProvider orderProvider) const override;

private:
    void inferLocalSchema();
    /// The child's fields without the unnested one, followed by the row fields; throws on a name collision.
    [[nodiscard]] std::vector<UnqualifiedUnboundField> outputFields(std::vector<UnqualifiedUnboundField> childFields) const;

    static constexpr std::string_view NAME = "Unnest";
    Identifier unnestedField;
    Schema<UnqualifiedUnboundField, Ordered> rowSchema;

    std::optional<LogicalOperator> child;
    TraitSet traitSet;
    std::optional<Schema<UnqualifiedUnboundField, Unordered>> outputSchema;
};

template <>
struct Reflector<TypedLogicalOperator<UnnestLogicalOperator>>
{
    Reflected operator()(const TypedLogicalOperator<UnnestLogicalOperator>& op, const ReflectionContext& context) const;
};

template <>
struct Unreflector<TypedLogicalOperator<UnnestLogicalOperator>>
{
    using ContextType = std::shared_ptr<ReflectedPlan>;
    ContextType plan;
    explicit Unreflector(ContextType plan);
    TypedLogicalOperator<UnnestLogicalOperator> operator()(const Reflected& rfl, const ReflectionContext& context) const;
};

static_assert(LogicalOperatorConcept<UnnestLogicalOperator>);

}

namespace NES::detail
{
struct ReflectedUnnestLogicalOperator
{
    OperatorId operatorId{OperatorId::INVALID};
    std::optional<Identifier> unnestedField;
    std::optional<Schema<UnqualifiedUnboundField, Ordered>> rowSchema;
};
}

template <>
struct std::hash<NES::UnnestLogicalOperator>
{
    size_t operator()(const NES::UnnestLogicalOperator& op) const noexcept;
};
