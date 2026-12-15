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

#include <LoweringRules/LowerToPhysical/LowerToPhysicalInferModel.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ranges>

#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <DataTypes/UnboundSchema.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Inference/BatchInferModelPhysicalOperator.hpp>
#include <Inference/BatchInferenceOperatorHandler.hpp>
#include <Inference/CrossBufferBatchInferModelPhysicalOperator.hpp>
#include <Inference/CrossBufferBatchingPhysicalOperator.hpp>
#include <Inference/InferenceVariants.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <LoweringRules/AbstractLoweringRule.hpp>
#include <Operators/InferModelLogicalOperator.hpp>
#include <Operators/LogicalOperator.hpp>
#include <Runtime/Execution/OperatorHandler.hpp>
#include <RuntimeStatistics/InferenceOperatorStatistics.hpp>
#include <Schema/Schema.hpp>
#include <Traits/InferenceBatchingTrait.hpp>
#include <Traits/InferenceExecutionTrait.hpp>
#include <Traits/MemoryLayoutTypeTrait.hpp>
#include <Traits/OutputOriginIdsTrait.hpp>
#include <Util/Logger/Logger.hpp>
#include <Util/SchemaFactory.hpp>
#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>
#include <ErrorHandling.hpp>
#include <InferModelPhysicalOperator.hpp>
#include <Inference.hpp>
#include <InferenceOptions.hpp>
#include <LoweringRuleRegistry.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>

namespace NES
{

LoweringRuleResultSubgraph LowerToPhysicalInferModel::apply(LogicalOperator logicalOperator)
{
    PRECONDITION(logicalOperator.tryGetAs<InferModelLogicalOperator>(), "Expected an InferModelLogicalOperator");
    const auto inferModelOp = logicalOperator.getAs<InferModelLogicalOperator>();

    /// Move the imported model to its executable form. Deliberately deferred to
    /// lowering so the coordinator only ships the imported IR across the wire. The
    /// schema and signature travel with the `ImportedModel` and are propagated by
    /// `compileModel`, so no extra wiring is needed here.
    const auto execution = logicalOperator.getTraitSet().tryGet<InferenceExecutionTrait>();
    const auto options = execution.has_value() ? execution.value()->options : InferenceOptions{};
    auto compiled = compileModel(inferModelOp.get().getModel().getImported(), options);
    if (!compiled)
    {
        throw CannotLoadModel("Failed to compile model during lowering: {}", compiled.error().message);
    }
    auto model = std::move(*compiled);

    /// The int8 variant is compiled the same way, so an adaptive optimizer on the worker can switch to it.
    std::optional<CompiledModel> int8Variant;
    if (const auto& variant = inferModelOp.get().getInt8Variant(); variant.has_value())
    {
        auto compiledVariant = compileModel(variant->getImported(), options);
        if (!compiledVariant)
        {
            throw CannotLoadModel(
                "Failed to compile the int8 variant {} of model {} during lowering: {}",
                variant->getName(),
                inferModelOp.get().getModel().getName(),
                compiledVariant.error().message);
        }
        int8Variant = std::move(*compiledVariant);
    }

    /// Create the physical operator. Both input and output field names come from the model's
    /// declared schema. The runtime `record.read` lookup matches by canonical identifier text,
    /// and `withInferredSchema` already verified the child carries fields with these names.
    /// The inference operators own their thread-local runtime pools, while cross-buffer batching needs an OperatorHandler.
    const auto toIdList = [](const auto& fields)
    {
        return fields
            | std::views::transform([](const UnqualifiedUnboundField& field)
                                    { return static_cast<QualifiedIdentifier>(field.getFullyQualifiedName()); })
            | std::ranges::to<std::vector>();
    };
    /// VARSIZED is the bulk-byte escape hatch: the validation when a model is created enforces
    /// that a VARSIZED side has exactly one field, so checking the first field is sufficient.
    const auto& modelInputs = inferModelOp.get().getModel().getSchema().inputs;
    const auto& modelOutputs = inferModelOp.get().getModel().getSchema().outputs;
    const bool varsizedInput = modelInputs.size() > 0 && modelInputs.begin()->getDataType().isType(DataType::Type::VARSIZED);
    const bool varsizedOutput = modelOutputs.size() > 0 && modelOutputs.begin()->getDataType().isType(DataType::Type::VARSIZED);
    ModelTensorAccess tensors(
        toIdList(modelInputs), toIdList(modelOutputs), varsizedInput, varsizedOutput, model.inputSize(), model.outputSize());

    const auto memoryLayoutTypeTrait = logicalOperator.getTraitSet().tryGet<MemoryLayoutTypeTrait>();
    PRECONDITION(memoryLayoutTypeTrait.has_value(), "Expected a memory layout type trait");
    const auto memoryLayoutType = memoryLayoutTypeTrait.value()->memoryLayout;

    const auto physicalOutputSchema = createPhysicalOutputSchema(logicalOperator.getTraitSet());
    const auto physicalInputSchema = createPhysicalOutputSchema(inferModelOp.get().getChildren().at(0).getTraitSet());

    const auto batching = logicalOperator.getTraitSet().tryGet<InferenceBatchingTrait>();

    /// The confidence field of the model is a FLOAT32 output (see RegisteredModel::create), read from the output tensor.
    std::optional<ConfidenceLocation> confidence;
    if (const auto& confidenceField = inferModelOp.get().getModel().getSettings().confidenceField; confidenceField.has_value())
    {
        const auto index = std::ranges::distance(
            modelOutputs.begin(),
            std::ranges::find_if(
                modelOutputs, [&](const auto& field) { return fmt::format("{}", field.getFullyQualifiedName()) == *confidenceField; }));
        INVARIANT(
            !varsizedOutput && static_cast<size_t>(index) < modelOutputs.size(),
            "The confidence field {} is not a scalar output of model {}",
            *confidenceField,
            inferModelOp.get().getModel().getName());
        confidence = ConfidenceLocation{
            .field = *confidenceField, .offset = static_cast<size_t>(index) * sizeof(float), .stride = tensors.getOutputTupleSize()};
    }

    /// Counted only if the worker collects runtime statistics; the operator registers them when its pipeline is set up.
    auto statistics = std::make_shared<InferenceOperatorStatistics>(
        logicalOperator.getId(),
        InferenceOperatorConfiguration{
            .model = inferModelOp.get().getModel().getName(),
            .batchSize = batching.has_value() ? batching.value()->batchSize : 1,
            .execution = fmt::format("{}/{}", magic_enum::enum_name(options.executionMode), magic_enum::enum_name(options.precision)),
            .confidence = std::move(confidence)});

    auto variants = InferenceVariants{
        .operatorId = logicalOperator.getId(),
        .model = std::move(model),
        .int8Variant = std::move(int8Variant),
        .maxConfidenceDrop = inferModelOp.get().getModel().getSettings().maxConfidenceDrop,
        .activeBatchSize = std::make_shared<std::atomic<uint64_t>>(batching.has_value() ? batching.value()->batchSize : 1)};

    if (!batching.has_value())
    {
        NES_DEBUG("Lowering InferModel operator for model '{}' to InferModelPhysicalOperator", inferModelOp.get().getModel().getName())
        const auto wrapper = std::make_shared<PhysicalOperatorWrapper>(
            InferModelPhysicalOperator(std::move(variants), std::move(tensors), std::move(statistics)),
            physicalInputSchema,
            physicalOutputSchema,
            memoryLayoutType,
            memoryLayoutType,
            PhysicalOperatorWrapper::PipelineLocation::INTERMEDIATE);
        std::vector leaves(logicalOperator.getChildren().size(), wrapper);
        return {.root = wrapper, .leaves = {leaves}};
    }

    /// A batch holds the records as they enter the operator, so their model outputs can be attached after inference.
    /// Their model inputs are written straight into the input tensor, so the batch only keeps their other fields.
    const auto batchSize = batching.value()->batchSize;

    if (batching.value()->strategy == InferenceBatchingStrategy::INTRA_BUFFER)
    {
        NES_DEBUG(
            "Lowering InferModel operator for model '{}' to BatchInferModelPhysicalOperator with batch size {}",
            inferModelOp.get().getModel().getName(),
            batchSize)
        const auto wrapper = std::make_shared<PhysicalOperatorWrapper>(
            BatchInferModelPhysicalOperator(std::move(variants), std::move(tensors), physicalInputSchema, batchSize, std::move(statistics)),
            physicalInputSchema,
            physicalOutputSchema,
            memoryLayoutType,
            memoryLayoutType,
            PhysicalOperatorWrapper::PipelineLocation::INTERMEDIATE);
        std::vector leaves(logicalOperator.getChildren().size(), wrapper);
        return {.root = wrapper, .leaves = {leaves}};
    }

    /// Cross-buffer batching ends the input pipeline in a batching operator and starts a new pipeline at the inference.
    /// The handler renumbers the batches under the operator's own output origin (see OriginIdInferenceRule).
    const auto outputOriginIds = logicalOperator.getTraitSet().get<OutputOriginIdsTrait>();
    PRECONDITION(std::ranges::size(*outputOriginIds) == 1, "Cross-buffer batched inference expects one output origin id");
    const auto inputOriginIds = inferModelOp.get().getChildren().at(0).getTraitSet().get<OutputOriginIdsTrait>();

    NES_DEBUG(
        "Lowering InferModel operator for model '{}' to cross-buffer batched inference with batch size {}",
        inferModelOp.get().getModel().getName(),
        batchSize)
    const auto handlerId = getNextOperatorHandlerId();
    auto handler = std::make_shared<BatchInferenceOperatorHandler>(
        *inputOriginIds | std::ranges::to<std::vector>(),
        (*outputOriginIds)[0],
        batchSize,
        getSizeInBytes(tensors.makeBatchLayout(physicalInputSchema)->getSchema()),
        tensors.getInputTupleSize(),
        statistics,
        variants.activeBatchSize);

    auto batchingWrapper = std::make_shared<PhysicalOperatorWrapper>(
        CrossBufferBatchingPhysicalOperator(handlerId, tensors, physicalInputSchema),
        physicalInputSchema,
        physicalInputSchema,
        memoryLayoutType,
        memoryLayoutType,
        handlerId,
        handler,
        PhysicalOperatorWrapper::PipelineLocation::EMIT);
    auto inferenceWrapper = std::make_shared<PhysicalOperatorWrapper>(
        CrossBufferBatchInferModelPhysicalOperator(
            std::move(variants), std::move(tensors), physicalInputSchema, batchSize, std::move(statistics)),
        physicalInputSchema,
        physicalOutputSchema,
        memoryLayoutType,
        memoryLayoutType,
        handlerId,
        handler,
        PhysicalOperatorWrapper::PipelineLocation::SCAN,
        std::vector{batchingWrapper});

    std::vector leaves(logicalOperator.getChildren().size(), batchingWrapper);
    return {.root = inferenceWrapper, .leaves = {leaves}};
}

}
