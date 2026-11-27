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
#include <cstdint>
#include <string>
#include <string_view>
#include <typeinfo>
#include <Traits/Trait.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/ReflectionFwd.hpp>

namespace NES
{

/// How the tuples of an inference batch are gathered.
enum class InferenceBatchingStrategy : uint8_t
{
    /// Batches are gathered from the tuples of one input buffer inside the pipeline that runs the inference.
    INTRA_BUFFER,
    /// Batches are gathered across input buffers by a pipeline breaker.
    /// Used when the input carries few tuples per buffer, e.g.,
    /// the results of a windowed aggregation, where a single buffer rarely fills a batch.
    CROSS_BUFFER
};

/// Marks an InferModel operator for batched inference with `batchSize` tuples per model invocation.
/// InferModel operators without this trait infer one tuple at a time.
struct InferenceBatchingTrait final
{
    static constexpr std::string_view NAME = "InferenceBatching";
    uint64_t batchSize;
    InferenceBatchingStrategy strategy;

    InferenceBatchingTrait(uint64_t batchSize, InferenceBatchingStrategy strategy);

    [[nodiscard]] const std::type_info& getType() const;

    bool operator==(const InferenceBatchingTrait& other) const;

    [[nodiscard]] size_t hash() const;

    [[nodiscard]] std::string explain(ExplainVerbosity) const;

    [[nodiscard]] std::string_view getName() const;

    friend Reflector<InferenceBatchingTrait>;
};

template <>
struct Reflector<InferenceBatchingTrait>
{
    Reflected operator()(const InferenceBatchingTrait& trait, const ReflectionContext& context) const;
};

template <>
struct Unreflector<InferenceBatchingTrait>
{
    InferenceBatchingTrait operator()(const Reflected& reflected, const ReflectionContext& context) const;
};

static_assert(TraitConcept<InferenceBatchingTrait>);

}

namespace NES::detail
{
struct ReflectedInferenceBatchingTrait
{
    uint64_t batchSize;
    InferenceBatchingStrategy strategy;
};
}
