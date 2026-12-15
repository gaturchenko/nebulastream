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

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifier.hpp>
#include <Operators/InferModelLogicalOperator.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Plans/LogicalPlan.hpp>
#include <Rules/Static/DecideInferenceBatchingRule.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Traits/InferenceBatchingTrait.hpp>
#include <Util/Logger/LogLevel.hpp>
#include <Util/Logger/impl/NesLogger.hpp>
#include <gtest/gtest.h>
#include <BaseUnitTest.hpp>
#include <Model.hpp>
#include <OptimizerTestUtils.hpp>

namespace NES
{
/// NOLINTBEGIN(bugprone-unchecked-optional-access, readability-magic-numbers)
class DecideInferenceBatchingRuleTest : public Testing::BaseUnitTest
{
public:
    static void SetUpTestSuite() { Logger::setupLogging("DecideInferenceBatchingRuleTest.log", LogLevel::LOG_DEBUG); }

    OptimizerTestUtils utils;

    /// Sink < InferModel < Source with the given model file and declared settings.
    /// Returns the batch size the rule decides for the InferModel operator, or nullopt if it does not batch.
    std::optional<uint64_t> decide(const std::string& modelFile, const ModelSettings& settings)
    {
        const auto model = RegisteredModel::create(
            "tiny",
            std::filesystem::path{INFERENCE_TEST_DATA} / modelFile,
            ModelSchema{
                .inputs = Schema<UnqualifiedUnboundField, Ordered>{UnqualifiedUnboundField{
                    Identifier::parse("blob_in"), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}}},
                .outputs = Schema<UnqualifiedUnboundField, Ordered>{UnqualifiedUnboundField{
                    Identifier::parse("blob_out"), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}}}},
            settings);
        auto source = utils.createSource(
            "frames",
            Schema<UnqualifiedUnboundField, Ordered>{UnqualifiedUnboundField{
                Identifier::parse("blob_in"), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}}});
        auto inferModel = TypedLogicalOperator<InferModelLogicalOperator>{model, LogicalOperator{source}};
        auto sink = utils.createSink(
            inferModel,
            "results",
            Schema<UnqualifiedUnboundField, Ordered>{
                UnqualifiedUnboundField{Identifier::parse("blob_in"), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}},
                UnqualifiedUnboundField{
                    Identifier::parse("blob_out"), DataType{DataType::Type::VARSIZED, DataType::NULLABLE::NOT_NULLABLE}}});

        const auto decided = DecideInferenceBatchingRule{}.apply(utils.createPlan(sink));
        const auto op = decided.getRootOperators().at(0).getChildren().at(0);
        EXPECT_TRUE(op.tryGetAs<InferModelLogicalOperator>().has_value());
        const auto trait = op.getTraitSet().tryGet<InferenceBatchingTrait>();
        if (!trait.has_value())
        {
            return std::nullopt;
        }
        EXPECT_EQ(trait.value()->strategy, InferenceBatchingStrategy::INTRA_BUFFER);
        return trait.value()->batchSize;
    }
};

TEST_F(DecideInferenceBatchingRuleTest, DeclaredBatchSizeBatches)
{
    EXPECT_EQ(
        decide(
            "tiny_dynamic_batch.onnx",
            ModelSettings{.batchSize = 4, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}),
        4);
}

TEST_F(DecideInferenceBatchingRuleTest, NoDeclaredBatchSizeRunsUnbatched)
{
    EXPECT_EQ(decide("tiny_dynamic_batch.onnx", ModelSettings{}), std::nullopt);
    /// tiny_identity.onnx declares a fixed batch dimension of 1.
    EXPECT_EQ(decide("tiny_identity.onnx", ModelSettings{}), std::nullopt);
}

TEST_F(DecideInferenceBatchingRuleTest, DeclaredBatchSizeOneRunsUnbatched)
{
    EXPECT_EQ(
        decide(
            "tiny_dynamic_batch.onnx",
            ModelSettings{.batchSize = 1, .confidenceField = std::nullopt, .int8Variant = std::nullopt, .maxConfidenceDrop = std::nullopt}),
        std::nullopt);
}

/// NOLINTEND(bugprone-unchecked-optional-access, readability-magic-numbers)
}
