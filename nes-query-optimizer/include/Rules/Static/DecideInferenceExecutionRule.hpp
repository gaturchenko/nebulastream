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
#include <InferenceOptions.hpp>
#include <PlanRuleRegistry.hpp>

namespace NES
{

/// Decides the execution mode and floating-point precision of each InferModel operator.
/// If the configured InferenceOptions override the defaults, it attaches an InferenceExecutionTrait.
/// Lowering compiles the model with the options of that trait, or with the defaults without one.
class DecideInferenceExecutionRule
{
public:
    static PlanRuleRegistryReturnType create(PlanRuleRegistryArguments arguments);

    explicit DecideInferenceExecutionRule(const InferenceOptions options) : options(options) { }

    static constexpr std::string_view NAME = "DecideInferenceExecutionRule";

    [[nodiscard]] LogicalPlan apply(const LogicalPlan& queryPlan) const;
    [[nodiscard]] std::set<std::type_index> needs() const;

    bool operator==(const DecideInferenceExecutionRule& other) const;

private:
    InferenceOptions options;
};

static_assert(RuleConcept<DecideInferenceExecutionRule, LogicalPlan>);
}
