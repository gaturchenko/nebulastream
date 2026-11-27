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

#include <QueryOptimizerConfiguration.hpp>

#include <cstdint>
#include <expected>
#include <string>
#include <Configurations/ConfigField.hpp>
#include <Configurations/ConfigLiteral.hpp>
#include <Configurations/Enums/EnumWrapper.hpp>
#include <Configurations/InstantiatedConfigValue.hpp>
#include <Identifiers/Identifier.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Variant.hpp>
#include <ErrorHandling.hpp>
#include <InferenceOptions.hpp>
#include <QueryOptimizerNetworkConfiguration.hpp>

namespace NES
{

namespace
{

/// NOLINTBEGIN(bugprone-throwing-static-initialization)
const ConfigField<StreamJoinStrategy> JOIN_STRATEGY{
    Identifier::parse("join_strategy"),
    "Join Strategy"
    "[NESTED_LOOP_JOIN|HASH_JOIN|OPTIMIZER_CHOOSES].",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<std::string>(literal, expectedType<std::string>())
            .and_then(
                [](std::string value) -> std::expected<StreamJoinStrategy, Exception>
                {
                    if (const auto parsed = EnumWrapper{value}.asEnum<StreamJoinStrategy>())
                    {
                        return *parsed;
                    }
                    return std::unexpected{InvalidConfigParameter(
                        "Invalid join strategy, must be NESTED_LOOP_JOIN, HASH_JOIN or OPTIMIZER_CHOOSES: {}", value)};
                });
    },
    StreamJoinStrategy::OPTIMIZER_CHOOSES,
    "OPTIMIZER_CHOOSES"};

const ConfigField<uint64_t> INFERENCE_BATCH_SIZE{
    Identifier::parse("inference_batch_size"),
    "Inference Batch Size",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<int64_t>(literal, expectedType<uint64_t>())
            .and_then(narrowConfigValue<int64_t, uint64_t>)
            .and_then(
                [](const uint64_t value) -> std::expected<uint64_t, Exception>
                {
                    if (value == 0)
                    {
                        return std::unexpected{InvalidConfigParameter("Inference batch size cannot be zero")};
                    }
                    return value;
                });
    },
    uint64_t{1}};

const ConfigField<InferenceExecutionMode> INFERENCE_EXECUTION_MODE{
    Identifier::parse("inference_execution_mode"),
    "Inference Execution Mode [ACCURACY|PERFORMANCE]. PERFORMANCE lets the backend compute in a lower floating-point "
    "precision and quantize dynamically. Static int8 quantization in a model runs on int8 kernels in both modes.",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<std::string>(literal, expectedType<std::string>())
            .and_then(
                [](std::string value) -> std::expected<InferenceExecutionMode, Exception>
                {
                    if (const auto parsed = EnumWrapper{value}.asEnum<InferenceExecutionMode>())
                    {
                        return *parsed;
                    }
                    return std::unexpected{
                        InvalidConfigParameter("Invalid inference execution mode, must be ACCURACY or PERFORMANCE: {}", value)};
                });
    },
    InferenceExecutionMode::ACCURACY,
    "ACCURACY"};

const ConfigField<InferencePrecision> INFERENCE_PRECISION{
    Identifier::parse("inference_precision"),
    "Inference Precision [DEFAULT|F32|BF16|F16]. Overrides the floating-point precision the execution mode picks. "
    "BF16 and F16 fall back to F32 on CPUs without hardware support.",
    [](const ConfigLiteral& literal)
    {
        return tryGetOr<std::string>(literal, expectedType<std::string>())
            .and_then(
                [](std::string value) -> std::expected<InferencePrecision, Exception>
                {
                    if (const auto parsed = EnumWrapper{value}.asEnum<InferencePrecision>())
                    {
                        return *parsed;
                    }
                    return std::unexpected{
                        InvalidConfigParameter("Invalid inference precision, must be DEFAULT, F32, BF16 or F16: {}", value)};
                });
    },
    InferencePrecision::DEFAULT,
    "DEFAULT"};
/// NOLINTEND(bugprone-throwing-static-initialization)

}

Schema<QualifiedErasedConfigField, Ordered> QueryOptimizerConfiguration::getConfigSchema()
{
    return createConfigSchema(
        Identifier::parse("optimizer"),
        JOIN_STRATEGY,
        INFERENCE_BATCH_SIZE,
        INFERENCE_EXECUTION_MODE,
        INFERENCE_PRECISION,
        QueryOptimizerNetworkConfiguration::getConfigSchema());
}

QueryOptimizerConfiguration QueryOptimizerConfiguration::fromConfig(const InstantiatedConfig& config)
{
    return {
        config.get(JOIN_STRATEGY),
        QueryOptimizerNetworkConfiguration::fromConfig(config),
        config.get(INFERENCE_BATCH_SIZE),
        InferenceOptions{.executionMode = config.get(INFERENCE_EXECUTION_MODE), .precision = config.get(INFERENCE_PRECISION)}};
}

}
