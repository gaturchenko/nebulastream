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

#include <Traits/InferenceExecutionTrait.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <typeinfo>

#include <Traits/Trait.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/Reflection.hpp>
#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>
#include <InferenceOptions.hpp>

namespace NES
{

InferenceExecutionTrait::InferenceExecutionTrait(const InferenceOptions options) : options(options)
{
}

const std::type_info& InferenceExecutionTrait::getType() const
{
    return typeid(InferenceExecutionTrait);
}

bool InferenceExecutionTrait::operator==(const InferenceExecutionTrait& other) const
{
    return options == other.options;
}

size_t InferenceExecutionTrait::hash() const
{
    return static_cast<size_t>(magic_enum::enum_integer(options.executionMode))
        ^ (static_cast<size_t>(magic_enum::enum_integer(options.precision)) << 1U);
}

std::string InferenceExecutionTrait::explain(ExplainVerbosity) const
{
    return fmt::format(
        "InferenceExecutionTrait: {} / {}", magic_enum::enum_name(options.executionMode), magic_enum::enum_name(options.precision));
}

std::string_view InferenceExecutionTrait::getName() const
{
    return NAME;
}

Reflected Reflector<InferenceExecutionTrait>::operator()(const InferenceExecutionTrait& trait, const ReflectionContext& context) const
{
    return context.reflect(
        detail::ReflectedInferenceExecutionTrait{.executionMode = trait.options.executionMode, .precision = trait.options.precision});
}

InferenceExecutionTrait Unreflector<InferenceExecutionTrait>::operator()(const Reflected& reflected, const ReflectionContext& context) const
{
    auto [executionMode, precision] = context.unreflect<detail::ReflectedInferenceExecutionTrait>(reflected);
    return InferenceExecutionTrait{InferenceOptions{.executionMode = executionMode, .precision = precision}};
}

}
