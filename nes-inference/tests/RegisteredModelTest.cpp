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
#include <optional>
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
#include <fmt/format.h>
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

/// A VARSIZED input and 100 FLOAT32 outputs O0..O99, which fit the [1,100] output of tiny_identity.onnx.
ModelSchema scalarOutputSchema()
{
    std::vector<UnqualifiedUnboundField> outputs;
    for (size_t index = 0; index < 100; ++index)
    {
        outputs.emplace_back(
            Identifier::parse(fmt::format("o{}", index)), DataType{DataType::Type::FLOAT32, DataType::NULLABLE::NOT_NULLABLE});
    }
    return ModelSchema{
        .inputs = singleVarsizedField("blob_in"), .outputs = outputs | std::ranges::to<Schema<UnqualifiedUnboundField, Ordered>>()};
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
        RegisteredModel::create(
            "batched",
            dynamicBatchPath(),
            varsizedSchema(),
            ModelSettings{.batchSize = 8, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt})
            .getSettings()
            .batchSize,
        8);
    EXPECT_FALSE(RegisteredModel::create("default", dynamicBatchPath(), varsizedSchema()).getSettings().batchSize.has_value());
}

TEST(RegisteredModelTest, RejectsBatchSizeForModelWithFixedBatch)
{
    EXPECT_ANY_THROW(
        RegisteredModel::create(
            "fixed",
            fixedBatchPath(),
            varsizedSchema(),
            ModelSettings{
                .batchSize = 8, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
    /// Batch size 1 only disables batching, which every model supports.
    EXPECT_NO_THROW(
        RegisteredModel::create(
            "fixed",
            fixedBatchPath(),
            varsizedSchema(),
            ModelSettings{
                .batchSize = 1, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
}

TEST(RegisteredModelTest, RejectsBatchSizeZero)
{
    EXPECT_ANY_THROW(
        RegisteredModel::create(
            "zero",
            dynamicBatchPath(),
            varsizedSchema(),
            ModelSettings{
                .batchSize = 0, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
}

TEST(RegisteredModelTest, ReflectionKeepsSettings)
{
    const ReflectionContext context{};
    for (const auto& settings :
         {ModelSettings{.batchSize = 8, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt},
          ModelSettings{}})
    {
        const auto model = RegisteredModel::create("batched", dynamicBatchPath(), varsizedSchema(), settings);
        const auto roundTripped = context.unreflect<RegisteredModel>(context.reflect(model));
        EXPECT_EQ(roundTripped.getSettings(), settings);
        EXPECT_EQ(roundTripped, model);
    }
    const auto withConfidence = RegisteredModel::create(
        "confident",
        fixedBatchPath(),
        scalarOutputSchema(),
        ModelSettings{.batchSize = std::nullopt, .confidenceField = "o5", .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt});
    EXPECT_EQ(context.unreflect<RegisteredModel>(context.reflect(withConfidence)), withConfidence);
}

TEST(RegisteredModelTest, ConfidenceFieldMustBeAFloatOutput)
{
    const auto model = RegisteredModel::create(
        "confident",
        fixedBatchPath(),
        scalarOutputSchema(),
        ModelSettings{.batchSize = std::nullopt, .confidenceField = "o5", .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt});
    /// Kept in the canonical form of the field's name.
    EXPECT_EQ(model.getSettings().confidenceField, fmt::format("{}", Identifier::parse("o5")));

    EXPECT_ANY_THROW(
        RegisteredModel::create(
            "unknown",
            fixedBatchPath(),
            scalarOutputSchema(),
            ModelSettings{
                .batchSize = std::nullopt, .confidenceField = "o100", .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
    EXPECT_ANY_THROW(
        RegisteredModel::create(
            "input",
            fixedBatchPath(),
            scalarOutputSchema(),
            ModelSettings{
                .batchSize = std::nullopt, .confidenceField = "blob_in", .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
    EXPECT_ANY_THROW(
        RegisteredModel::create(
            "varsized",
            dynamicBatchPath(),
            varsizedSchema(),
            ModelSettings{
                .batchSize = std::nullopt, .confidenceField = "blob_out", .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}));
}

TEST(RegisteredModelTest, Int8VariantNeedsAConfidenceField)
{
    const auto settings = [](std::optional<std::string> confidence, std::optional<std::string> variant, std::optional<double> drop)
    {
        return ModelSettings{
            .batchSize = std::nullopt,
            .confidenceField = std::move(confidence),
            .int8Variant = std::move(variant),
            .maxConfidenceDrop = drop};
    };
    const auto model = RegisteredModel::create("confident", fixedBatchPath(), scalarOutputSchema(), settings("o5", "smaller", 0.1));
    EXPECT_EQ(model.getSettings().int8Variant, fmt::format("{}", Identifier::parse("smaller")));
    EXPECT_EQ(model.getSettings().maxConfidenceDrop, 0.1);

    EXPECT_ANY_THROW(
        RegisteredModel::create("blind", fixedBatchPath(), scalarOutputSchema(), settings(std::nullopt, "smaller", std::nullopt)));
    EXPECT_ANY_THROW(RegisteredModel::create("self", fixedBatchPath(), scalarOutputSchema(), settings("o5", "self", std::nullopt)));
    EXPECT_ANY_THROW(RegisteredModel::create("drop", fixedBatchPath(), scalarOutputSchema(), settings("o5", "smaller", 1.5)));
}

/// NOLINTEND(readability-magic-numbers)
}
