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

#include <set>
#include <string_view>
#include <typeindex>
#include <Plans/LogicalPlan.hpp>
#include <Rules/Rule.hpp>
#include <PlanRuleRegistry.hpp>

namespace NES
{

/// Decides whether and how each InferModel operator batches its model invocations.
/// The batch size of an operator is the one declared with its model.
/// If it is above 1, the operator gets an InferenceBatchingTrait, otherwise configured single-tuple.
/// The catalog only accepts such a size for a model with a dynamic batch dimension.
/// The strategy is INTRA_BUFFER by default and CROSS_BUFFER when the operator consumes the results of a windowed aggregation.
class DecideInferenceBatchingRule
{
public:
    static PlanRuleRegistryReturnType create(PlanRuleRegistryArguments arguments);

    static constexpr std::string_view NAME = "DecideInferenceBatchingRule";

    [[nodiscard]] LogicalPlan apply(const LogicalPlan& queryPlan) const;
    [[nodiscard]] std::set<std::type_index> needs() const;

    bool operator==(const DecideInferenceBatchingRule& other) const;
};

static_assert(RuleConcept<DecideInferenceBatchingRule, LogicalPlan>);
}
