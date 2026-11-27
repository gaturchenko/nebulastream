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

#include <Traits/InferenceBatchingTrait.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <typeinfo>

#include <Traits/Trait.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/Reflection.hpp>
#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>
#include <ErrorHandling.hpp>

namespace NES
{

InferenceBatchingTrait::InferenceBatchingTrait(const uint64_t batchSize, const InferenceBatchingStrategy strategy)
    : batchSize(batchSize), strategy(strategy)
{
    PRECONDITION(batchSize > 1, "An InferenceBatchingTrait needs a batch size above 1, got {}", batchSize);
}

const std::type_info& InferenceBatchingTrait::getType() const
{
    return typeid(InferenceBatchingTrait);
}

bool InferenceBatchingTrait::operator==(const InferenceBatchingTrait& other) const
{
    return batchSize == other.batchSize && strategy == other.strategy;
}

size_t InferenceBatchingTrait::hash() const
{
    return std::hash<uint64_t>{}(batchSize) ^ (static_cast<size_t>(magic_enum::enum_integer(strategy)) << 1U);
}

std::string InferenceBatchingTrait::explain(ExplainVerbosity) const
{
    return fmt::format("InferenceBatchingTrait: {} x {}", batchSize, magic_enum::enum_name(strategy));
}

std::string_view InferenceBatchingTrait::getName() const
{
    return NAME;
}

Reflected Reflector<InferenceBatchingTrait>::operator()(const InferenceBatchingTrait& trait, const ReflectionContext& context) const
{
    return context.reflect(detail::ReflectedInferenceBatchingTrait{.batchSize = trait.batchSize, .strategy = trait.strategy});
}

InferenceBatchingTrait Unreflector<InferenceBatchingTrait>::operator()(const Reflected& reflected, const ReflectionContext& context) const
{
    auto [batchSize, strategy] = context.unreflect<detail::ReflectedInferenceBatchingTrait>(reflected);
    /// A serialized plan comes from outside, so reject a bad batch size instead of tripping the constructor's precondition.
    if (batchSize <= 1)
    {
        throw CannotDeserialize("An InferenceBatchingTrait needs a batch size above 1, got {}", batchSize);
    }
    return InferenceBatchingTrait{batchSize, strategy};
}

}
