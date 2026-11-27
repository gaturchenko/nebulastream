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
#include <string>
#include <string_view>
#include <typeinfo>
#include <Traits/Trait.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/ReflectionFwd.hpp>
#include <InferenceOptions.hpp>

namespace NES
{

/// Marks an InferModel operator whose model executes with other than the default InferenceOptions
/// (ACCURACY, DEFAULT precision). InferModel operators without this trait execute with the defaults.
struct InferenceExecutionTrait final
{
    static constexpr std::string_view NAME = "InferenceExecution";
    InferenceOptions options;

    explicit InferenceExecutionTrait(InferenceOptions options);

    [[nodiscard]] const std::type_info& getType() const;

    bool operator==(const InferenceExecutionTrait& other) const;

    [[nodiscard]] size_t hash() const;

    [[nodiscard]] std::string explain(ExplainVerbosity) const;

    [[nodiscard]] std::string_view getName() const;

    friend Reflector<InferenceExecutionTrait>;
};

template <>
struct Reflector<InferenceExecutionTrait>
{
    Reflected operator()(const InferenceExecutionTrait& trait, const ReflectionContext& context) const;
};

template <>
struct Unreflector<InferenceExecutionTrait>
{
    InferenceExecutionTrait operator()(const Reflected& reflected, const ReflectionContext& context) const;
};

static_assert(TraitConcept<InferenceExecutionTrait>);

}

namespace NES::detail
{
struct ReflectedInferenceExecutionTrait
{
    InferenceExecutionMode executionMode;
    InferencePrecision precision;
};
}
