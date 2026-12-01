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

#include <Rules/Static/DecideInferenceBatchingRule.hpp>

#include <set>
#include <typeindex>
#include <typeinfo>
#include <vector>

#include <Operators/InferModelLogicalOperator.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Operators/ProjectionLogicalOperator.hpp>
#include <Operators/SelectionLogicalOperator.hpp>
#include <Operators/Windows/WindowedAggregationLogicalOperator.hpp>
#include <Plans/LogicalPlan.hpp>
#include <Rules/Barriers/FixedPlanStructureBarrier.hpp>
#include <Rules/PlanVisitor.hpp>
#include <Traits/InferenceBatchingTrait.hpp>
#include <Traits/TraitSet.hpp>
#include <PlanRuleRegistry.hpp>

namespace NES
{

namespace
{

bool consumesWindowedAggregation(const LogicalOperator& inferModel)
{
    auto children = inferModel.getChildren();
    while (children.size() == 1)
    {
        const auto child = children.front();
        if (child.tryGetAs<WindowedAggregationLogicalOperator>().has_value())
        {
            return true;
        }
        if (!child.tryGetAs<SelectionLogicalOperator>().has_value() && !child.tryGetAs<ProjectionLogicalOperator>().has_value())
        {
            return false;
        }
        children = child.getChildren();
    }
    return false;
}

}

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
std::set<std::type_index> DecideInferenceBatchingRule::needs() const
{
    return {typeid(FixedPlanStructureBarrier)};
}

LogicalPlan DecideInferenceBatchingRule::apply(const LogicalPlan& queryPlan) const
{
    PlanVisitor<> visitor{
        [](const LogicalOperator& op, const std::vector<LogicalOperator>& children) -> PlanVisitor<>::UpResult
        {
            auto rebuilt = op.withChildren(children);
            const auto inferModel = rebuilt.tryGetAs<InferModelLogicalOperator>();
            if (!inferModel.has_value())
            {
                return rebuilt;
            }
            /// The batch size is declared with the model, otherwise run unbatched.
            const auto batchSize = inferModel.value().get().getModel().getSettings().batchSize.value_or(1);
            if (batchSize <= 1)
            {
                return rebuilt;
            }
            const auto strategy
                = consumesWindowedAggregation(rebuilt) ? InferenceBatchingStrategy::CROSS_BUFFER : InferenceBatchingStrategy::INTRA_BUFFER;
            auto traitSet = rebuilt.getTraitSet();
            tryInsert(traitSet, InferenceBatchingTrait{batchSize, strategy});
            return rebuilt.withTraitSet(traitSet);
        }};

    return visitor.apply(queryPlan);
}

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
bool DecideInferenceBatchingRule::operator==(const DecideInferenceBatchingRule&) const
{
    return true;
}

/// NOLINTNEXTLINE(performance-unnecessary-value-param)
PlanRuleRegistryReturnType DecideInferenceBatchingRule::create(PlanRuleRegistryArguments /*arguments*/)
{
    return DecideInferenceBatchingRule{};
}
}
