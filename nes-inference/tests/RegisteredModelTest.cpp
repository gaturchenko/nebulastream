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

#include <filesystem>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifier.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Reflection.hpp>
#include <gtest/gtest.h>
#include <Model.hpp>

namespace NES
{
namespace
{
Schema<UnqualifiedUnboundField, Ordered> singleVarsizedField(std::string_view name)
{
    return std::vector{UnqualifiedUnboundField{
               Identifier::parse(std::string{name}), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}}}
    | std::ranges::to<Schema<UnqualifiedUnboundField, Ordered>>();
}

ModelSchema varsizedSchema()
{
    return ModelSchema{.inputs = singleVarsizedField("blob_in"), .outputs = singleVarsizedField("blob_out")};
}

/// tiny_dynamic_batch.onnx: f32 identity with shape ["batch",100] on each side.
std::filesystem::path dynamicBatchPath()
{
    return std::filesystem::path(INFERENCE_TEST_DATA) / "tiny_dynamic_batch.onnx";
}

/// tiny_identity.onnx: f32, input and output shape [1,100], so its batch dimension is fixed to 1.
std::filesystem::path fixedBatchPath()
{
    return std::filesystem::path(INFERENCE_TEST_DATA) / "tiny_identity.onnx";
}
}

/// The settings of CREATE MODEL ... SET (...): the model keeps them, validates them against the model file, and they
/// survive the reflection through which the coordinator's catalog hands a model to the optimizer.
/// NOLINTBEGIN(readability-magic-numbers)

TEST(RegisteredModelTest, KeepsDeclaredBatchSize)
{
    EXPECT_EQ(
        RegisteredModel::create("batched", dynamicBatchPath(), varsizedSchema(), ModelSettings{.batchSize = 8}).getSettings().batchSize, 8);
    EXPECT_FALSE(RegisteredModel::create("default", dynamicBatchPath(), varsizedSchema()).getSettings().batchSize.has_value());
}

TEST(RegisteredModelTest, RejectsBatchSizeForModelWithFixedBatch)
{
    EXPECT_ANY_THROW(RegisteredModel::create("fixed", fixedBatchPath(), varsizedSchema(), ModelSettings{.batchSize = 8}));
    /// Batch size 1 only disables batching, which every model supports.
    EXPECT_NO_THROW(RegisteredModel::create("fixed", fixedBatchPath(), varsizedSchema(), ModelSettings{.batchSize = 1}));
}

TEST(RegisteredModelTest, RejectsBatchSizeZero)
{
    EXPECT_ANY_THROW(RegisteredModel::create("zero", dynamicBatchPath(), varsizedSchema(), ModelSettings{.batchSize = 0}));
}

TEST(RegisteredModelTest, ReflectionKeepsSettings)
{
    const ReflectionContext context{};
    for (const auto settings : {ModelSettings{.batchSize = 8}, ModelSettings{}})
    {
        const auto model = RegisteredModel::create("batched", dynamicBatchPath(), varsizedSchema(), settings);
        const auto roundTripped = context.unreflect<RegisteredModel>(context.reflect(model));
        EXPECT_EQ(roundTripped.getSettings(), settings);
        EXPECT_EQ(roundTripped, model);
    }
}

/// NOLINTEND(readability-magic-numbers)
}
