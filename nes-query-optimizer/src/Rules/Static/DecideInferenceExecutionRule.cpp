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

#include <Rules/Static/DecideInferenceExecutionRule.hpp>

#include <set>
#include <typeindex>
#include <typeinfo>
#include <vector>

#include <Operators/InferModelLogicalOperator.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Plans/LogicalPlan.hpp>
#include <Rules/Barriers/FixedPlanStructureBarrier.hpp>
#include <Rules/PlanVisitor.hpp>
#include <Traits/InferenceExecutionTrait.hpp>
#include <Traits/TraitSet.hpp>
#include <InferenceOptions.hpp>
#include <PlanRuleRegistry.hpp>

namespace NES
{

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
std::set<std::type_index> DecideInferenceExecutionRule::needs() const
{
    return {typeid(FixedPlanStructureBarrier)};
}

LogicalPlan DecideInferenceExecutionRule::apply(const LogicalPlan& queryPlan) const
{
    if (options == InferenceOptions{})
    {
        return queryPlan;
    }
    PlanVisitor<> visitor{
        [this](const LogicalOperator& op, const std::vector<LogicalOperator>& children) -> PlanVisitor<>::UpResult
        {
            auto rebuilt = op.withChildren(children);
            if (!rebuilt.tryGetAs<InferModelLogicalOperator>().has_value())
            {
                return rebuilt;
            }
            auto traitSet = rebuilt.getTraitSet();
            tryInsert(traitSet, InferenceExecutionTrait{options});
            return rebuilt.withTraitSet(traitSet);
        }};

    return visitor.apply(queryPlan);
}

bool DecideInferenceExecutionRule::operator==(const DecideInferenceExecutionRule& other) const
{
    return options == other.options;
}

/// NOLINTNEXTLINE(performance-unnecessary-value-param)
PlanRuleRegistryReturnType DecideInferenceExecutionRule::create(PlanRuleRegistryArguments arguments)
{
    return DecideInferenceExecutionRule{arguments.defaultQueryOptimization.inferenceOptions};
}
}
