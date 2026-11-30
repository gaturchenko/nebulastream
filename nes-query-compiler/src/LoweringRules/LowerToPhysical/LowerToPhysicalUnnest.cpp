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

#include <LoweringRules/LowerToPhysical/LowerToPhysicalUnnest.hpp>

#include <cstddef>
#include <memory>
#include <vector>

#include <DataTypes/UnboundField.hpp>
#include <LoweringRules/AbstractLoweringRule.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Operators/UnnestLogicalOperator.hpp>
#include <Traits/FieldMappingTrait.hpp>
#include <Traits/MemoryLayoutTypeTrait.hpp>
#include <Util/SchemaFactory.hpp>
#include <ErrorHandling.hpp>
#include <LoweringRuleRegistry.hpp>
#include <PhysicalOperator.hpp>
#include <UnnestPhysicalOperator.hpp>

namespace NES
{

LoweringRuleResultSubgraph LowerToPhysicalUnnest::apply(LogicalOperator logicalOperator)
{
    PRECONDITION(logicalOperator.tryGetAs<UnnestLogicalOperator>(), "Expected an UnnestLogicalOperator");
    const auto unnest = logicalOperator.getAs<UnnestLogicalOperator>();
    const auto traitSet = logicalOperator.getTraitSet();
    const auto childTraitSet = unnest->getChild().getTraitSet();

    /// The unnested field is read under the child's physical name, the row fields are written under this operator's.
    const auto childField = unnest->getChild().getOutputSchema()[unnest->getUnnestedField()];
    PRECONDITION(childField.has_value(), "UNNEST field {} is not in the child's output schema", unnest->getUnnestedField());
    const auto unnestedFieldName = childTraitSet.get<FieldMappingTrait>()->getMapping(childField->unbound());
    PRECONDITION(unnestedFieldName.has_value(), "No field mapping for UNNEST field {}", unnest->getUnnestedField());

    const auto fieldMapping = traitSet.get<FieldMappingTrait>();
    std::vector<UnnestPhysicalOperator::RowField> rowFields;
    size_t offset = 0;
    for (const auto& field : unnest->getRowSchema())
    {
        const auto name = fieldMapping->getMapping(field);
        PRECONDITION(name.has_value(), "No field mapping for UNNEST row field {}", field.getFullyQualifiedName());
        rowFields.push_back({.name = name.value(), .type = field.getDataType(), .offset = offset});
        offset += field.getDataType().getSizeInBytesWithoutNull();
    }

    const auto memoryLayoutType = traitSet.get<MemoryLayoutTypeTrait>()->memoryLayout;
    const auto wrapper = std::make_shared<PhysicalOperatorWrapper>(
        UnnestPhysicalOperator(unnestedFieldName.value(), std::move(rowFields), unnest->getRowSize()),
        createPhysicalOutputSchema(childTraitSet),
        createPhysicalOutputSchema(traitSet),
        memoryLayoutType,
        memoryLayoutType,
        PhysicalOperatorWrapper::PipelineLocation::INTERMEDIATE);

    std::vector leaves(logicalOperator.getChildren().size(), wrapper);
    return {.root = wrapper, .leaves = {leaves}};
}

}
