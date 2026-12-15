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

#include <Model.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <openssl/evp.h>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <Identifiers/Identifier.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Reflection.hpp>
#include <fmt/format.h>
#include <ErrorHandling.hpp>
#include <Inference.hpp>

namespace NES
{

namespace detail
{
struct ReflectedImportedModel
{
    std::optional<std::string> modelGraph;
    std::optional<std::string> modelWeights;
    std::optional<std::string> functionName;
    std::optional<std::vector<size_t>> inputShape;
    std::optional<std::vector<size_t>> outputShape;
    std::optional<bool> dynamicBatch;
};

struct
    ReflectedRegisteredModel /// NOLINT(bugprone-exception-escape) defaulted special members on a struct holding optionals of vector-backed types trip the check; no real escape
{
    std::optional<std::string> name;
    std::optional<std::string> path;
    std::optional<Reflected> imported;
    std::optional<Schema<UnqualifiedUnboundField, Ordered>> inputs;
    std::optional<Schema<UnqualifiedUnboundField, Ordered>> outputs;
    /// Absent in plans serialized before model settings existed, which then read as no settings.
    std::optional<uint64_t> batchSize;
    std::optional<std::string> confidenceField;
    std::optional<std::string> int8Variant;
    std::optional<double> maxConfidenceDrop;
};
}

namespace
{

std::string bytesToBase64(std::span<const std::byte> data)
{
    if (data.empty())
    {
        return {};
    }
    constexpr auto maxEncodableInputSize = static_cast<size_t>(std::numeric_limits<int>::max() / 4) * 3;
    if (data.size() > maxEncodableInputSize)
    {
        throw CannotSerialize("Model payload is too large for OpenSSL base64 encoding");
    }

    std::string encoded(((data.size() + 2) / 3) * 4, '\0');
    const auto encodedLen = EVP_EncodeBlock(
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) OpenSSL EVP API requires unsigned char*
        reinterpret_cast<unsigned char*>(encoded.data()),
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) OpenSSL EVP API requires unsigned char*
        reinterpret_cast<const unsigned char*>(data.data()),
        static_cast<int>(data.size()));
    encoded.resize(static_cast<size_t>(encodedLen));
    return encoded;
}

detail::RefCountedByteBuffer base64ToBytes(std::string_view data)
{
    if (data.empty())
    {
        return {};
    }
    if (data.size() % 4 != 0)
    {
        throw CannotDeserialize("Invalid base64 model payload length");
    }
    if (data.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    {
        throw CannotDeserialize("Base64 model payload is too large for OpenSSL decoding");
    }

    const auto thirdIsPadding = data[data.size() - 2] == '=';
    const auto fourthIsPadding = data[data.size() - 1] == '=';
    if (thirdIsPadding && !fourthIsPadding)
    {
        throw CannotDeserialize("Invalid base64 model payload padding");
    }

    std::vector<std::byte> decoded((data.size() / 4) * 3);
    const auto decodedLen = EVP_DecodeBlock(
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) OpenSSL EVP API requires unsigned char*
        reinterpret_cast<unsigned char*>(decoded.data()),
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) OpenSSL EVP API requires unsigned char*
        reinterpret_cast<const unsigned char*>(data.data()),
        static_cast<int>(data.size()));
    if (decodedLen < 0)
    {
        throw CannotDeserialize("Invalid base64 model payload character");
    }

    const auto padding = static_cast<size_t>(thirdIsPadding) + static_cast<size_t>(fourthIsPadding);
    decoded.resize(static_cast<size_t>(decodedLen) - padding);
    return detail::RefCountedByteBuffer::fromBytes(decoded);
}

}

Reflected Reflector<ImportedModel>::operator()(const ImportedModel& model, const ReflectionContext& context) const
{
    return context.reflect(
        detail::ReflectedImportedModel{
            .modelGraph = std::make_optional(bytesToBase64(model.getBackendModel().modelGraphView())),
            .modelWeights = std::make_optional(bytesToBase64(model.getBackendModel().modelWeightsView())),
            .functionName = std::make_optional(model.getFunctionName()),
            .inputShape = std::make_optional(model.getInputShape()),
            .outputShape = std::make_optional(model.getOutputShape()),
            .dynamicBatch = std::make_optional(model.supportsBatching())});
}

ImportedModel Unreflector<ImportedModel>::operator()(const Reflected& rfl, const ReflectionContext& context) const
{
    auto reflected = context.unreflect<detail::ReflectedImportedModel>(rfl);
    return ImportedModel{
        detail::OpenVinoModel{
            .modelGraph = base64ToBytes(reflected.modelGraph.value_or(std::string{})),
            .modelWeights = base64ToBytes(reflected.modelWeights.value_or(std::string{}))},
        reflected.functionName.value_or(std::string{}),
        reflected.inputShape.value_or(std::vector<size_t>{}),
        reflected.outputShape.value_or(std::vector<size_t>{}),
        reflected.dynamicBatch.value_or(false)};
}

Reflected Reflector<RegisteredModel>::operator()(const RegisteredModel& model, const ReflectionContext& context) const
{
    return context.reflect(
        detail::ReflectedRegisteredModel{
            .name = std::make_optional(model.getName()),
            .path = std::make_optional(model.getPath().string()),
            .imported = std::make_optional(Reflector<ImportedModel>{}(model.getImported(), context)),
            .inputs = std::make_optional(model.getSchema().inputs),
            .outputs = std::make_optional(model.getSchema().outputs),
            .batchSize = model.getSettings().batchSize,
            .confidenceField = model.getSettings().confidenceField,
            .int8Variant = model.getSettings().int8Variant,
            .maxConfidenceDrop = model.getSettings().maxConfidenceDrop});
}

RegisteredModel Unreflector<RegisteredModel>::operator()(const Reflected& rfl, const ReflectionContext& context) const
{
    auto [name, path, imported, inputs, outputs, batchSize, confidenceField, int8Variant, maxConfidenceDrop]
        = context.unreflect<detail::ReflectedRegisteredModel>(rfl);
    if (!name.has_value() || !path.has_value() || !imported.has_value() || !inputs.has_value() || !outputs.has_value())
    {
        throw CannotDeserialize("Failed to deserialize RegisteredModel");
    }

    ModelSchema schema{.inputs = inputs.value(), .outputs = outputs.value()};
    return RegisteredModel{
        std::move(name).value(),
        std::filesystem::path(std::move(path).value()),
        context.unreflect<ImportedModel>(imported.value()),
        std::move(schema),
        ModelSettings{
            .batchSize = batchSize,
            .confidenceField = std::move(confidenceField),
            .int8Variant = std::move(int8Variant),
            .maxConfidenceDrop = maxConfidenceDrop}};
}

RegisteredModel RegisteredModel::create(std::string name, std::filesystem::path path, ModelSchema schema, ModelSettings settings)
{
    if (!std::filesystem::exists(path))
    {
        throw InvalidStatement("Model path does not exist: {}", path);
    }

    /// Coordinator-side: only import the model — signature is scraped during
    /// import. The compile step runs later on the worker, during lowering.
    auto imported = importModel(path);
    if (!imported)
    {
        throw CannotLoadModel("Failed to import model '{}': {}", name, imported.error().message);
    }

    /// The runtime is f32-only and the physical operator writes/reads one f32
    /// slot per non-VARSIZED field. So declared fields must be FLOAT32, except
    /// for the bulk-byte VARSIZED escape hatch — a single field that mirrors
    /// the whole tensor verbatim. Validating this here makes
    /// `model ↔ modelSchema` compatibility an invariant downstream.
    const auto validateSide
        = [&](const Schema<UnqualifiedUnboundField, Ordered>& fields, const std::vector<size_t>& tensorShape, std::string_view role)
    {
        bool hasVarsized = false;
        for (const auto& field : fields)
        {
            const auto type = field.getDataType().type;
            if (type != DataType::Type::FLOAT32 && type != DataType::Type::VARSIZED)
            {
                throw CannotLoadModel(
                    "Model '{}' {} field '{}': type must be FLOAT32 or VARSIZED", name, role, field.getFullyQualifiedName());
            }
            if (type == DataType::Type::VARSIZED)
            {
                hasVarsized = true;
            }
        }
        if (hasVarsized && fields.size() != 1)
        {
            throw CannotLoadModel("Model '{}' {}: VARSIZED requires exactly one {} field but got {}", name, role, role, fields.size());
        }
        if (!hasVarsized)
        {
            const size_t elementCount = std::accumulate(tensorShape.begin(), tensorShape.end(), size_t{1}, std::multiplies<>());
            if (fields.size() != elementCount)
            {
                throw CannotLoadModel(
                    "Model '{}' {}: declared {} field(s) but tensor has {} element(s)", name, role, fields.size(), elementCount);
            }
        }
    };
    validateSide(schema.inputs, imported->getInputShape(), "input");
    validateSide(schema.outputs, imported->getOutputShape(), "output");

    if (settings.batchSize.has_value())
    {
        if (*settings.batchSize == 0)
        {
            throw InvalidConfigParameter("Model '{}': INFERENCE.BATCH_SIZE must be at least 1", name);
        }
        /// A pinned batch size is an explicit request, so a model that cannot be batched fails here.
        if (*settings.batchSize > 1 and not imported->supportsBatching())
        {
            throw InvalidConfigParameter(
                "Model '{}' cannot run with INFERENCE.BATCH_SIZE {}: its batch dimension is not dynamic or its output does not "
                "grow with the batch",
                name,
                *settings.batchSize);
        }
    }

    if (settings.confidenceField.has_value())
    {
        /// Stored in the canonical form of the field's name, which the lowering looks up.
        const auto wanted = fmt::format("{}", Identifier::parse(*settings.confidenceField));
        const auto field = std::ranges::find_if(
            schema.outputs, [&wanted](const auto& output) { return fmt::format("{}", output.getFullyQualifiedName()) == wanted; });
        if (field == schema.outputs.end())
        {
            throw InvalidConfigParameter("Model '{}': INFERENCE.CONFIDENCE names '{}', which is not an output field", name, wanted);
        }
        if (not field->getDataType().isType(DataType::Type::FLOAT32))
        {
            throw InvalidConfigParameter(
                "Model '{}': the confidence field '{}' must be a FLOAT32 output, not {}", name, wanted, field->getDataType());
        }
        settings.confidenceField = wanted;
    }
    if (settings.int8Variant.has_value())
    {
        /// Stored in the canonical form of the model's name, under which the catalog finds it.
        settings.int8Variant = fmt::format("{}", Identifier::parse(*settings.int8Variant));
        if (*settings.int8Variant == fmt::format("{}", Identifier::parse(name)))
        {
            throw InvalidConfigParameter("Model '{}' cannot be its own INFERENCE.INT8_VARIANT", name);
        }
    }
    if (settings.int8Variant.has_value() and not settings.confidenceField.has_value())
    {
        throw InvalidConfigParameter(
            "Model '{}': INFERENCE.INT8_VARIANT needs INFERENCE.CONFIDENCE, which guards the accuracy of the variant", name);
    }
    if (settings.maxConfidenceDrop.has_value() and not(*settings.maxConfidenceDrop >= 0.0 and *settings.maxConfidenceDrop <= 1.0))
    {
        throw InvalidConfigParameter("Model '{}': INFERENCE.MAX_CONFIDENCE_DROP must be in [0, 1]", name);
    }

    return {std::move(name), std::move(path), std::move(*imported), std::move(schema), std::move(settings)};
}

}
