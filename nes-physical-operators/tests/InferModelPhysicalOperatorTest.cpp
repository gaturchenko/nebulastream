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

#include <Inference/BatchInferModelPhysicalOperator.hpp>
#include <Inference/BatchInferenceOperatorHandler.hpp>
#include <Inference/CrossBufferBatchInferModelPhysicalOperator.hpp>
#include <Inference/CrossBufferBatchingPhysicalOperator.hpp>
#include <Inference/InferenceVariants.hpp>
#include <Inference/ModelTensorAccess.hpp>
#include <EmitOperatorHandler.hpp>
#include <EmitPhysicalOperator.hpp>
#include <InferModelPhysicalOperator.hpp>
#include <Inference.hpp>
#include <Model.hpp>
#include <PhysicalOperator.hpp>
#include <ScanPhysicalOperator.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <DataTypes/DataType.hpp>
#include <DataTypes/UnboundField.hpp>
#include <DataTypes/UnboundSchema.hpp>
#include <Identifiers/Identifier.hpp>
#include <Identifiers/Identifiers.hpp>
#include <Identifiers/NESStrongType.hpp>
#include <Identifiers/QualifiedIdentifier.hpp>
#include <Interface/BufferRef/LowerSchemaProvider.hpp>
#include <Interface/PagedVector/PagedVectorRef.hpp>
#include <Pipelines/CompiledExecutablePipelineStage.hpp>
#include <Runtime/AbstractBufferProvider.hpp>
#include <Runtime/Allocator/NesDefaultMemoryAllocator.hpp>
#include <Runtime/BufferManager.hpp>
#include <Runtime/Execution/OperatorHandler.hpp>
#include <Runtime/TupleBuffer.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Sequencing/SequenceData.hpp>
#include <Time/Timestamp.hpp>
#include <Util/Logger/LogLevel.hpp>
#include <Util/Logger/Logger.hpp>
#include <Util/Logger/impl/NesLogger.hpp>
#include <fmt/format.h>
#include <folly/Synchronized.h>
#include <gtest/gtest.h>
#include <BaseUnitTest.hpp>
#include <ErrorHandling.hpp>
#include <Pipeline.hpp>
#include <PipelineExecutionContext.hpp>
#include <TestTupleBuffer.hpp>
#include <options.hpp>

namespace NES
{

constexpr size_t bufferSize = 8192;
constexpr uint32_t NUMBER_OF_POOLED_BUFFERS = 200;
constexpr NES::BufferAlignment BUFFER_ALIGNMENT{64};
constexpr double UNPOOLED_MEMORY_FRACTION = 0.9;
constexpr size_t TOTAL_MEMORY_IN_BYTES = 10 * static_cast<size_t>(NUMBER_OF_POOLED_BUFFERS) * bufferSize;

class InferModelPhysicalOperatorTest : public Testing::BaseUnitTest
{
    /// NOLINTBEGIN(readability-magic-numbers, readability-identifier-length, bugprone-unchecked-optional-access, fuchsia-default-arguments-declarations)
protected:
    struct MockedPipelineContext final : PipelineExecutionContext
    {
        bool emitBuffer(const TupleBuffer& buffer, ContinuationPolicy) override
        {
            buffers.wlock()->emplace_back(buffer);
            return true;
        }

        TupleBuffer allocateTupleBuffer() override { return bufferManager->getBufferBlocking(); }

        [[nodiscard]] WorkerThreadId getWorkerThreadId() const override { return threadId; }

        [[nodiscard]] uint64_t getNumberOfWorkerThreads() const override { return numWorkerThreads; }

        [[nodiscard]] std::shared_ptr<AbstractBufferProvider> getBufferManager() const override { return bufferManager; }

        [[nodiscard]] PipelineId getPipelineId() const override { return PipelineId(1); }

        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>>& getOperatorHandlers() override
        {
            return *operatorHandlers;
        }

        void setOperatorHandlers(std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>>& opHandlers) override
        {
            operatorHandlers = &opHandlers;
        }

        void repeatTask(const TupleBuffer&, std::chrono::milliseconds) override { INVARIANT(false, "This function should not be called"); }

        ///NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members) lifetime is ensured by the fixture
        folly::Synchronized<std::vector<TupleBuffer>>& buffers;
        std::shared_ptr<BufferManager> bufferManager;
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>>* operatorHandlers = nullptr;
        WorkerThreadId threadId = INITIAL<WorkerThreadId>;
        uint64_t numWorkerThreads = 1;

        MockedPipelineContext(
            folly::Synchronized<std::vector<TupleBuffer>>& buffers,
            std::shared_ptr<BufferManager> bufferManager,
            WorkerThreadId threadId = INITIAL<WorkerThreadId>,
            uint64_t numWorkerThreads = 1)
            : buffers(buffers), bufferManager(std::move(bufferManager)), threadId(threadId), numWorkerThreads(numWorkerThreads)
        {
        }
    };

    /// Result of createInferencePipeline — everything needed to run the pipeline.
    struct InferencePipeline
    {
        std::shared_ptr<Pipeline> pipeline;
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> handlers;
    };

public:
    static void SetUpTestSuite()
    {
        Logger::setupLogging("InferModelPhysicalOperatorTest.log", LogLevel::LOG_DEBUG);
        NES_DEBUG("Setup InferModelPhysicalOperatorTest test class.");

        const std::string base = std::string(INFERENCE_TEST_DATA) + "/";

        const auto importAndCompile = [](const std::string& path) -> std::expected<CompiledModel, std::string>
        {
            auto imported = NES::importModel(path);
            if (!imported)
            {
                return std::unexpected(imported.error().message);
            }
            auto compiled = NES::compileModel(*imported);
            if (!compiled)
            {
                return std::unexpected(compiled.error().message);
            }
            return std::move(*compiled);
        };

        auto identityResult = importAndCompile(base + "tiny_identity.onnx");
        if (!identityResult.has_value())
        {
            NES_WARNING("Identity model unavailable for InferModelPhysicalOperatorTest: {}", identityResult.error());
        }
        else
        {
            identityModel = std::move(*identityResult);
        }

        auto reductionResult = importAndCompile(base + "tiny_reduction.onnx");
        if (!reductionResult.has_value())
        {
            NES_WARNING("Reduction model unavailable for InferModelPhysicalOperatorTest: {}", reductionResult.error());
        }
        else
        {
            reductionModel = std::move(*reductionResult);
        }

        auto affineResult = importAndCompile(base + "tiny_dynamic_affine.onnx");
        if (!affineResult.has_value())
        {
            NES_WARNING("Affine model unavailable for InferModelPhysicalOperatorTest: {}", affineResult.error());
        }
        else
        {
            affineModel = std::move(*affineResult);
        }

        auto affine4Result = importAndCompile(base + "tiny_dynamic_affine4.onnx");
        if (!affine4Result.has_value())
        {
            NES_WARNING("4-field affine model unavailable for InferModelPhysicalOperatorTest: {}", affine4Result.error());
        }
        else
        {
            affine4Model = std::move(*affine4Result);
        }

        auto expansionResult = importAndCompile(base + "tiny_expansion.onnx");
        if (!expansionResult.has_value())
        {
            NES_WARNING("Expansion model unavailable for InferModelPhysicalOperatorTest: {}", expansionResult.error());
        }
        else
        {
            expansionModel = std::move(*expansionResult);
        }
    }

    void SetUp() override { BaseUnitTest::SetUp(); }

    static std::string packFloatsToVarsized(const std::vector<float>& floats)
    {
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) float-to-byte packing
        const char* rawData = reinterpret_cast<const char*>(floats.data());
        return {rawData, floats.size() * sizeof(float)};
    }

    /// NOLINTNEXTLINE(fuchsia-default-arguments-declarations) test convenience default
    static std::vector<float> makeFloats(size_t count, float startValue = 1.0F)
    {
        std::vector<float> vec(count);
        /// NOLINTNEXTLINE(modernize-use-ranges) std::ranges::iota not yet available in libc++
        std::iota(vec.begin(), vec.end(), startValue);
        return vec;
    }

    static std::vector<std::string> makeOutputFieldNames(size_t count)
    {
        std::vector<std::string> names;
        names.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            names.push_back("out_" + std::to_string(i));
        }
        return names;
    }

    using TestSchema = Schema<UnqualifiedUnboundField, Ordered>;

    static UnqualifiedUnboundField makeField(std::string_view name, DataType::Type type)
    {
        return UnqualifiedUnboundField{Identifier::parse(std::string{name}), DataType{type, DataType::NULLABLE::NOT_NULLABLE}};
    }

    static std::vector<QualifiedIdentifier> toIdLists(const std::vector<std::string>& names)
    {
        return names | std::views::transform([](const std::string& n) { return QualifiedIdentifier::tryParse(n).value(); })
            | std::ranges::to<std::vector>();
    }

    static std::vector<QualifiedIdentifier> toIdLists(const TestSchema& schema)
    {
        return schema
            | std::views::transform([](const UnqualifiedUnboundField& f)
                                    { return static_cast<QualifiedIdentifier>(f.getFullyQualifiedName()); })
            | std::ranges::to<std::vector>();
    }

    /// Builds the input/output schemas for a VARSIZED-input inference test.
    static std::pair<TestSchema, TestSchema> makeSchemas(const std::vector<std::string>& outputFieldNames)
    {
        auto inputSchema = std::vector{makeField("input_blob", DataType::Type::VARSIZED)} | std::ranges::to<TestSchema>();

        std::vector<UnqualifiedUnboundField> outputFields;
        outputFields.push_back(makeField("input_blob", DataType::Type::VARSIZED));
        for (const auto& name : outputFieldNames)
        {
            outputFields.push_back(makeField(name, DataType::Type::FLOAT32));
        }
        auto outputSchema = std::move(outputFields) | std::ranges::to<TestSchema>();
        return {std::move(inputSchema), std::move(outputSchema)};
    }

    /// The model without an int8 variant, as an operator runs it.
    static InferenceVariants variantsOf(const NES::CompiledModel& model)
    {
        return InferenceVariants{
            .operatorId = INVALID<OperatorId>,
            .model = model,
            .int8Variant = std::nullopt,
            .maxConfidenceDrop = std::nullopt,
            .activeBatchSize = nullptr};
    }

    static ModelTensorAccess makeTensorAccess(
        const NES::CompiledModel& model,
        const std::vector<std::string>& inputFieldNames,
        const std::vector<std::string>& outputFieldNames,
        bool varsizedInput,
        bool varsizedOutput)
    {
        return ModelTensorAccess(
            toIdLists(inputFieldNames), toIdLists(outputFieldNames), varsizedInput, varsizedOutput, model.inputSize(), model.outputSize());
    }

    static Schema<QualifiedUnboundField, Ordered> toPhysicalSchema(const TestSchema& schema)
    {
        return schema | std::views::transform([](const UnqualifiedUnboundField& field) { return QualifiedUnboundField(field); })
            | std::ranges::to<Schema<QualifiedUnboundField, Ordered>>();
    }

    /// The handler for cross-buffer batching of records of `inputSchema` into batches of `batchSize`.
    static std::shared_ptr<BatchInferenceOperatorHandler>
    makeBatchHandler(const ModelTensorAccess& tensors, const TestSchema& inputSchema, const size_t batchSize)
    {
        return std::make_shared<BatchInferenceOperatorHandler>(
            std::vector{INITIAL<OriginId>},
            INITIAL<OriginId>,
            batchSize,
            getSizeInBytes(tensors.makeBatchLayout(toPhysicalSchema(inputSchema))->getSchema()),
            tensors.getInputTupleSize());
    }

    /// Creates a Scan -> InferModel -> Emit pipeline with the given model and schemas. A batch size above 1 uses
    /// intra-buffer batched inference.
    static InferencePipeline createInferencePipeline(
        const NES::CompiledModel& model,
        const TestSchema& inputSchema,
        const TestSchema& outputSchema,
        const std::vector<std::string>& inputFieldNames,
        const std::vector<std::string>& outputFieldNames,
        bool varsizedInput,
        bool varsizedOutput,
        size_t batchSize = 1)
    {
        auto inputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, inputSchema, MemoryLayoutType::ROW_LAYOUT);
        auto outputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, outputSchema, MemoryLayoutType::ROW_LAYOUT);

        ScanPhysicalOperator scan(inputBufRef, toIdLists(inputSchema));
        auto tensors = makeTensorAccess(model, inputFieldNames, outputFieldNames, varsizedInput, varsizedOutput);
        const EmitPhysicalOperator emit(OperatorHandlerId(1), outputBufRef);

        if (batchSize > 1)
        {
            BatchInferModelPhysicalOperator inferModel(variantsOf(model), std::move(tensors), toPhysicalSchema(inputSchema), batchSize);
            inferModel.setChild(PhysicalOperator(emit));
            scan.setChild(PhysicalOperator(inferModel));
        }
        else
        {
            InferModelPhysicalOperator inferModel(variantsOf(model), std::move(tensors));
            inferModel.setChild(PhysicalOperator(emit));
            scan.setChild(PhysicalOperator(inferModel));
        }

        auto pipeline = std::make_shared<Pipeline>(PhysicalOperator(scan));

        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> handlers;
        handlers[OperatorHandlerId(1)] = std::make_shared<EmitOperatorHandler>();

        return {.pipeline = std::move(pipeline), .handlers = std::move(handlers)};
    }

    /// Creates an input TupleBuffer with VARSIZED records, each containing packed floats.
    static TupleBuffer createInputBuffer(
        const TestSchema& inputSchema,
        const std::vector<std::vector<float>>& recordFloats,
        SequenceNumber sequenceNumber = SequenceNumber(1),
        Timestamp watermark = Timestamp(0))
    {
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        auto tupleBuffer = bufMgr->getBufferBlocking();
        tupleBuffer.setWatermark(watermark);
        tupleBuffer.setSequenceNumber(sequenceNumber);
        tupleBuffer.setChunkNumber(ChunkNumber(1));
        tupleBuffer.setLastChunk(true);
        tupleBuffer.setOriginId(INITIAL<OriginId>);

        Testing::TestTupleBuffer ttb(inputSchema);
        auto view = ttb.open(tupleBuffer, bufMgr.get());
        for (const auto& floats : recordFloats)
        {
            view.append(packFloatsToVarsized(floats));
        }
        return tupleBuffer;
    }

    /// Runs `inputBuffers` through Scan -> CrossBufferBatching and the emitted batches through
    /// CrossBufferBatchInferModel -> Emit on one thread, and returns the output buffers.
    static std::vector<TupleBuffer> runCrossBufferBatched(
        const NES::CompiledModel& model,
        const ModelTensorAccess& tensors,
        const TestSchema& inputSchema,
        const TestSchema& outputSchema,
        std::vector<TupleBuffer> inputBuffers,
        const size_t batchSize,
        const bool compiled)
    {
        nautilus::engine::Options options;
        options.setOption("engine.Compilation", compiled);
        options.setOption("engine.backend", std::string("mlir"));
        const auto handlerId = OperatorHandlerId(2);
        auto handler = makeBatchHandler(tensors, inputSchema, batchSize);

        auto inputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, inputSchema, MemoryLayoutType::ROW_LAYOUT);
        ScanPhysicalOperator scan(inputBufRef, toIdLists(inputSchema));
        scan.setChild(PhysicalOperator(CrossBufferBatchingPhysicalOperator(handlerId, tensors, toPhysicalSchema(inputSchema))));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> batchingHandlers{{handlerId, handler}};
        CompiledExecutablePipelineStage batchingStage(std::make_shared<Pipeline>(PhysicalOperator(scan)), batchingHandlers, options);

        auto outputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, outputSchema, MemoryLayoutType::ROW_LAYOUT);
        CrossBufferBatchInferModelPhysicalOperator inferModel(variantsOf(model), tensors, toPhysicalSchema(inputSchema), batchSize);
        inferModel.setChild(PhysicalOperator(EmitPhysicalOperator(OperatorHandlerId(1), outputBufRef)));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> inferenceHandlers{
            {OperatorHandlerId(1), std::make_shared<EmitOperatorHandler>()}, {handlerId, handler}};
        CompiledExecutablePipelineStage inferenceStage(
            std::make_shared<Pipeline>(PhysicalOperator(inferModel)), inferenceHandlers, options);

        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        folly::Synchronized<std::vector<TupleBuffer>> batches;
        MockedPipelineContext batchingPec{batches, bufMgr};
        batchingStage.start(batchingPec);
        for (auto& inputBuffer : inputBuffers)
        {
            batchingStage.execute(inputBuffer, batchingPec);
        }
        batchingStage.stop(batchingPec);

        folly::Synchronized<std::vector<TupleBuffer>> outputBuffers;
        MockedPipelineContext inferencePec{outputBuffers, bufMgr};
        inferenceStage.start(inferencePec);
        for (auto batch : *batches.rlock())
        {
            inferenceStage.execute(batch, inferencePec);
        }
        inferenceStage.stop(inferencePec);
        return *outputBuffers.rlock();
    }

    /// Creates an input TupleBuffer with records of an id followed by four FLOAT32 fields, or just the four fields.
    static TupleBuffer
    createFloatInputBuffer(const TestSchema& inputSchema, const std::vector<std::vector<float>>& records, const bool withId)
    {
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        auto tupleBuffer = bufMgr->getBufferBlocking();
        tupleBuffer.setWatermark(Timestamp(0));
        tupleBuffer.setSequenceNumber(SequenceNumber(1));
        tupleBuffer.setChunkNumber(ChunkNumber(1));
        tupleBuffer.setLastChunk(true);
        tupleBuffer.setOriginId(INITIAL<OriginId>);

        Testing::TestTupleBuffer ttb(inputSchema);
        auto view = ttb.open(tupleBuffer, bufMgr.get());
        for (size_t row = 0; row < records.size(); ++row)
        {
            const auto& r = records[row];
            if (withId)
            {
                view.append(static_cast<uint64_t>(row), r[0], r[1], r[2], r[3]);
            }
            else
            {
                view.append(r[0], r[1], r[2], r[3]);
            }
        }
        return tupleBuffer;
    }

    static inline std::optional<NES::CompiledModel> identityModel;
    /// y = 2x + 1 with a dynamic batch dimension, for the batched tests: only a dynamic batch dimension may be widened.
    static inline std::optional<NES::CompiledModel> affineModel;
    /// y = 2x + 1 over 4 FLOAT32 fields, with a dynamic batch.
    static inline std::optional<NES::CompiledModel> affine4Model;
    static inline std::optional<NES::CompiledModel> reductionModel;
    static inline std::optional<NES::CompiledModel> expansionModel;
};

/// Identity model with 1 record of 100 floats. Output matches input. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, IdentityModelCorrectness)
{
    if (!identityModel.has_value())
    {
        GTEST_SKIP() << "Identity model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    auto inputBuffer = createInputBuffer(inputSchema, {makeFloats(numFloats)});

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*identityModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
            {
                for (size_t i = 0; i < numFloats; ++i)
                {
                    EXPECT_NEAR(view[row]["out_" + std::to_string(i)].as<float>(), static_cast<float>(i + 1), 1e-5F)
                        << "Field out_" << i << " mismatch (compiled=" << compiled << ")";
                }
                ++totalRecords;
            }
        }
        EXPECT_EQ(totalRecords, 1U) << "(compiled=" << compiled << ")";
    }
}

/// Reduction model (100->10) with 1 record. Outputs are zeros. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, ReductionModelCorrectness)
{
    if (!reductionModel.has_value())
    {
        GTEST_SKIP() << "Reduction model unavailable in this environment";
    }
    constexpr size_t numOutputFloats = 10;
    const auto outputFieldNames = makeOutputFieldNames(numOutputFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    auto inputBuffer = createInputBuffer(inputSchema, {makeFloats(100)});

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*reductionModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
            {
                for (size_t i = 0; i < numOutputFloats; ++i)
                {
                    EXPECT_NEAR(view[row]["out_" + std::to_string(i)].as<float>(), 0.0F, 1e-5F)
                        << "Field out_" << i << " expected zero (compiled=" << compiled << ")";
                }
                ++totalRecords;
            }
        }
        EXPECT_EQ(totalRecords, 1U) << "(compiled=" << compiled << ")";
    }
}

/// Expansion model (10->100) with 1 record. Outputs are zeros. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, ExpansionModelCorrectness)
{
    if (!expansionModel.has_value())
    {
        GTEST_SKIP() << "Expansion model unavailable in this environment";
    }
    constexpr size_t numOutputFloats = 100;
    const auto outputFieldNames = makeOutputFieldNames(numOutputFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    auto inputBuffer = createInputBuffer(inputSchema, {makeFloats(10)});

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*expansionModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
            {
                for (size_t i = 0; i < numOutputFloats; ++i)
                {
                    EXPECT_NEAR(view[row]["out_" + std::to_string(i)].as<float>(), 0.0F, 1e-5F)
                        << "Field out_" << i << " expected zero (compiled=" << compiled << ")";
                }
                ++totalRecords;
            }
        }
        EXPECT_EQ(totalRecords, 1U) << "(compiled=" << compiled << ")";
    }
}

/// Identity model with 5 records per buffer. Per-record correctness. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, MultiRecordIdentity)
{
    if (!identityModel.has_value())
    {
        GTEST_SKIP() << "Identity model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t numRecords = 5;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);

    std::vector<std::vector<float>> inputs;
    inputs.reserve(numRecords);
    for (size_t row = 0; row < numRecords; ++row)
    {
        inputs.push_back(makeFloats(numFloats, static_cast<float>((row * numFloats) + 1)));
    }
    auto inputBuffer = createInputBuffer(inputSchema, inputs);

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*identityModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
            {
                for (size_t i = 0; i < numFloats; ++i)
                {
                    const auto expected = static_cast<float>((totalRecords * numFloats) + i + 1);
                    EXPECT_NEAR(view[row]["out_" + std::to_string(i)].as<float>(), expected, 1e-5F)
                        << "Record " << totalRecords << " field out_" << i << " (compiled=" << compiled << ")";
                }
                ++totalRecords;
            }
        }
        EXPECT_EQ(totalRecords, numRecords) << "(compiled=" << compiled << ")";
    }
}

/// Zero-record buffer produces zero output records. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, ZeroRecordBuffer)
{
    if (!identityModel.has_value())
    {
        GTEST_SKIP() << "Identity model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    auto inputBuffer = createInputBuffer(inputSchema, {});

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*identityModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            totalRecords += view.getNumberOfTuples();
        }
        EXPECT_EQ(totalRecords, 0U) << "(compiled=" << compiled << ")";
    }
}

/// 8 threads, 200 buffers each, shared compiled pipeline. Verifies correctness under concurrency.
TEST_F(InferModelPhysicalOperatorTest, ConcurrentStressTest)
{
    if (!identityModel.has_value())
    {
        GTEST_SKIP() << "Identity model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t numThreads = 8;
    constexpr size_t buffersPerThread = 200;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);

    /// Single shared pipeline
    auto [pipeline, handlers]
        = createInferencePipeline(*identityModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false);

    nautilus::engine::Options options;
    options.setOption("engine.Compilation", true);
    options.setOption("engine.backend", std::string("mlir"));
    CompiledExecutablePipelineStage stage(pipeline, handlers, options);

    folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
    emittedBuffers.wlock()->reserve(numThreads * buffersPerThread * 2);
    auto bufMgr = BufferManager::create(
        10 * static_cast<size_t>(numThreads) * buffersPerThread * 4 * bufferSize,
        UNPOOLED_MEMORY_FRACTION,
        BUFFER_ALIGNMENT,
        bufferSize,
        std::make_shared<NesDefaultMemoryAllocator>());

    {
        MockedPipelineContext startPec{emittedBuffers, bufMgr, INITIAL<WorkerThreadId>, static_cast<uint64_t>(numThreads)};
        stage.start(startPec);
    }

    const auto inputFloats = makeFloats(numFloats);

    /// Pre-create input buffers with unique sequence numbers
    std::vector<std::vector<TupleBuffer>> threadInputBuffers(numThreads);
    for (size_t tid = 0; tid < numThreads; ++tid)
    {
        threadInputBuffers[tid].reserve(buffersPerThread);
        for (size_t buf = 0; buf < buffersPerThread; ++buf)
        {
            auto inputBuf = createInputBuffer(inputSchema, {inputFloats});
            inputBuf.setSequenceNumber(SequenceNumber((tid * buffersPerThread) + buf + 1));
            inputBuf.setChunkNumber(INITIAL_CHUNK_NUMBER);
            inputBuf.setLastChunk(true);
            inputBuf.setOriginId(INITIAL<OriginId>);
            threadInputBuffers[tid].push_back(std::move(inputBuf));
        }
    }

    std::barrier<> startBarrier(static_cast<int>(numThreads) + 1);
    std::vector<std::jthread> threads;
    threads.reserve(numThreads);

    for (size_t tid = 0; tid < numThreads; ++tid)
    {
        threads.emplace_back(
            [tid, &threadInputBuffers, &stage, &emittedBuffers, &bufMgr, &startBarrier]()
            {
                MockedPipelineContext threadPec{emittedBuffers, bufMgr, WorkerThreadId(tid), static_cast<uint64_t>(numThreads)};
                startBarrier.arrive_and_wait();
                for (auto& inputBuf : threadInputBuffers[tid])
                {
                    stage.execute(inputBuf, threadPec);
                }
            });
    }

    startBarrier.arrive_and_wait();
    threads.clear();

    {
        MockedPipelineContext stopPec{emittedBuffers, bufMgr, INITIAL<WorkerThreadId>, static_cast<uint64_t>(numThreads)};
        stage.stop(stopPec);
    }

    const size_t expectedTotalRecords = numThreads * buffersPerThread;
    size_t totalRecords = 0;
    size_t correctRecords = 0;

    auto outputBuffers = *emittedBuffers.rlock();
    for (auto& outBuf : outputBuffers)
    {
        Testing::TestTupleBuffer ttb(outputSchema);
        auto view = ttb.open(outBuf);
        for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
        {
            bool recordCorrect = true;
            for (size_t i = 0; i < numFloats; ++i)
            {
                if (std::abs(view[row]["out_" + std::to_string(i)].as<float>() - static_cast<float>(i + 1)) > 1e-5F)
                {
                    recordCorrect = false;
                    break;
                }
            }
            if (recordCorrect)
            {
                ++correctRecords;
            }
            ++totalRecords;
        }
    }

    EXPECT_EQ(totalRecords, expectedTotalRecords) << "Expected " << expectedTotalRecords << " total output records";
    EXPECT_EQ(correctRecords, expectedTotalRecords) << "All output records should match identity model input";
}

/// Identity model with 1 record, output collected as a single VARSIZED blob. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, VarsizedOutputCorrectness)
{
    constexpr size_t numFloats = 100;

    /// Input schema: VARSIZED blob of packed floats
    auto inputSchema = std::vector{makeField("input_blob", DataType::Type::VARSIZED)} | std::ranges::to<TestSchema>();

    /// Output schema: input blob + single VARSIZED output blob
    auto outputSchema = std::vector{makeField("input_blob", DataType::Type::VARSIZED), makeField("output_blob", DataType::Type::VARSIZED)}
        | std::ranges::to<TestSchema>();

    auto inputBuffer = createInputBuffer(inputSchema, {makeFloats(numFloats)});
    if (!identityModel.has_value())
    {
        GTEST_SKIP() << "Identity model unavailable in this environment";
    }

    for (bool compiled : {false, true})
    {
        auto [pipeline, handlers] = createInferencePipeline(
            *identityModel, inputSchema, outputSchema, {"input_blob"}, {"output_blob"}, /*varsizedInput=*/true, /*varsizedOutput=*/true);
        CompiledExecutablePipelineStage stage(
            pipeline,
            handlers,
            [&]
            {
                nautilus::engine::Options opt;
                opt.setOption("engine.Compilation", compiled);
                opt.setOption("engine.backend", std::string("mlir"));
                return opt;
            }());

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        emittedBuffers.wlock()->reserve(16);
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t totalRecords = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
            {
                auto outputBlob = view[row]["output_blob"].as<std::string>();
                ASSERT_EQ(outputBlob.size(), numFloats * sizeof(float)) << "Output blob size mismatch (compiled=" << compiled << ")";

                /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) byte-to-float unpacking
                const auto* floatPtr = reinterpret_cast<const float*>(outputBlob.data());
                for (size_t i = 0; i < numFloats; ++i)
                {
                    /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
                    EXPECT_NEAR(floatPtr[i], static_cast<float>(i + 1), 1e-5F)
                        << "Float " << i << " mismatch in output blob (compiled=" << compiled << ")";
                }
                ++totalRecords;
            }
        }
        EXPECT_EQ(totalRecords, 1U) << "(compiled=" << compiled << ")";
    }
}

static nautilus::engine::Options engineOptions(const bool compiled)
{
    nautilus::engine::Options opt;
    opt.setOption("engine.Compilation", compiled);
    opt.setOption("engine.backend", std::string("mlir"));
    return opt;
}

/// Reads every record of `buffers` and returns, per record, its `numFloats` FLOAT32 outputs.
/// The output of tiny_dynamic_affine.onnx for `input`.
static std::vector<float> affine(std::vector<float> input)
{
    for (auto& value : input)
    {
        value = (2.0F * value) + 1.0F;
    }
    return input;
}

static std::vector<std::vector<float>>
readFloatOutputs(std::vector<TupleBuffer> buffers, const Schema<UnqualifiedUnboundField, Ordered>& outputSchema, size_t numFloats)
{
    std::vector<std::vector<float>> outputs;
    for (auto& outBuf : buffers)
    {
        Testing::TestTupleBuffer ttb(outputSchema);
        auto view = ttb.open(outBuf);
        for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
        {
            std::vector<float> values(numFloats);
            for (size_t i = 0; i < numFloats; ++i)
            {
                values[i] = view[row]["out_" + std::to_string(i)].as<float>();
            }
            outputs.push_back(std::move(values));
        }
    }
    return outputs;
}

/// Reads the pass-through `input_blob` of every record of `buffers`.
static std::vector<std::string>
readInputBlobs(std::vector<TupleBuffer> buffers, const Schema<UnqualifiedUnboundField, Ordered>& outputSchema)
{
    std::vector<std::string> blobs;
    for (auto& outBuf : buffers)
    {
        Testing::TestTupleBuffer ttb(outputSchema);
        auto view = ttb.open(outBuf);
        for (size_t row = 0; row < view.getNumberOfTuples(); ++row)
        {
            blobs.push_back(view[row]["input_blob"].as<std::string>());
        }
    }
    return blobs;
}

/// The model input slot of a blob of `input` for a model with `width` floats per tuple: truncated or zero-padded.
static std::vector<float> fitToSlot(std::vector<float> input, const size_t width)
{
    input.resize(width, 0.0F);
    return input;
}

/// Intra-buffer batching over one buffer of 11 records: with batch size 4 the buffer forms two full batches and a
/// zero-padded tail of 3, with batch size 16 a single partial batch. Every record keeps its own output and its input
/// order. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, IntraBufferBatchedAffine)
{
    if (!affineModel.has_value())
    {
        GTEST_SKIP() << "Affine model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t numRecords = 11;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);

    std::vector<std::vector<float>> inputs;
    for (size_t row = 0; row < numRecords; ++row)
    {
        inputs.push_back(makeFloats(numFloats, static_cast<float>((row * numFloats) + 1)));
    }
    auto inputBuffer = createInputBuffer(inputSchema, inputs);

    for (const size_t batchSize : {size_t{4}, size_t{16}})
    {
        for (const bool compiled : {false, true})
        {
            auto [pipeline, handlers] = createInferencePipeline(
                *affineModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false, batchSize);
            CompiledExecutablePipelineStage stage(pipeline, handlers, engineOptions(compiled));

            folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
            auto bufMgr = BufferManager::create(
                TOTAL_MEMORY_IN_BYTES,
                UNPOOLED_MEMORY_FRACTION,
                BUFFER_ALIGNMENT,
                bufferSize,
                std::make_shared<NesDefaultMemoryAllocator>());
            MockedPipelineContext pec{emittedBuffers, bufMgr};

            stage.start(pec);
            stage.execute(inputBuffer, pec);
            stage.stop(pec);

            const auto lockedBuffers = *emittedBuffers.rlock();
            for (const auto& outBuf : lockedBuffers)
            {
                EXPECT_EQ(outBuf.getSequenceNumber(), SequenceNumber(1)) << "batching must keep the input's sequence number";
            }
            const auto outputs = readFloatOutputs(lockedBuffers, outputSchema, numFloats);
            ASSERT_EQ(outputs.size(), numRecords) << "(batchSize=" << batchSize << ", compiled=" << compiled << ")";
            const auto blobs = readInputBlobs(lockedBuffers, outputSchema);
            ASSERT_EQ(blobs.size(), numRecords);
            for (size_t row = 0; row < numRecords; ++row)
            {
                EXPECT_EQ(outputs[row], affine(inputs[row]))
                    << "record " << row << " (batchSize=" << batchSize << ", compiled=" << compiled << ")";
                /// The model input is restored from the tensor, so it passes through unchanged.
                EXPECT_EQ(blobs[row], packFloatsToVarsized(inputs[row]))
                    << "record " << row << " (batchSize=" << batchSize << ", compiled=" << compiled << ")";
            }
        }
    }
}

/// Intra-buffer batching with a VARSIZED model output. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, IntraBufferBatchedVarsizedOutput)
{
    if (!affineModel.has_value())
    {
        GTEST_SKIP() << "Affine model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t numRecords = 5;
    auto inputSchema = std::vector{makeField("input_blob", DataType::Type::VARSIZED)} | std::ranges::to<TestSchema>();
    auto outputSchema = std::vector{makeField("input_blob", DataType::Type::VARSIZED), makeField("output_blob", DataType::Type::VARSIZED)}
        | std::ranges::to<TestSchema>();

    std::vector<std::vector<float>> inputs;
    for (size_t row = 0; row < numRecords; ++row)
    {
        inputs.push_back(makeFloats(numFloats, static_cast<float>((row * numFloats) + 1)));
    }
    auto inputBuffer = createInputBuffer(inputSchema, inputs);

    for (const bool compiled : {false, true})
    {
        auto [pipeline, handlers]
            = createInferencePipeline(*affineModel, inputSchema, outputSchema, {"input_blob"}, {"output_blob"}, true, true, 2);
        CompiledExecutablePipelineStage stage(pipeline, handlers, engineOptions(compiled));

        folly::Synchronized<std::vector<TupleBuffer>> emittedBuffers;
        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        MockedPipelineContext pec{emittedBuffers, bufMgr};

        stage.start(pec);
        stage.execute(inputBuffer, pec);
        stage.stop(pec);

        size_t row = 0;
        auto lockedBuffers = *emittedBuffers.rlock();
        for (auto& outBuf : lockedBuffers)
        {
            Testing::TestTupleBuffer ttb(outputSchema);
            auto view = ttb.open(outBuf);
            for (size_t i = 0; i < view.getNumberOfTuples(); ++i, ++row)
            {
                ASSERT_LT(row, numRecords);
                EXPECT_EQ(view[i]["output_blob"].as<std::string>(), packFloatsToVarsized(affine(inputs[row])))
                    << "record " << row << " (compiled=" << compiled << ")";
            }
        }
        EXPECT_EQ(row, numRecords) << "(compiled=" << compiled << ")";
    }
}

/// Cross-buffer batching: five input buffers of two records each pass a Scan -> CrossBufferBatching pipeline with batch
/// size 4. The handler emits two full batches while the input runs and the remaining two records when the pipeline
/// stops, numbered 1, 2, ... with non-decreasing watermarks, plus watermark-only buffers when the watermark advances
/// without a batch. The inference pipeline then restores all ten records with their outputs. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, CrossBufferBatchedAffine)
{
    if (!affineModel.has_value())
    {
        GTEST_SKIP() << "Affine model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t numBuffers = 5;
    constexpr size_t recordsPerBuffer = 2;
    constexpr size_t batchSize = 4;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    const auto handlerId = OperatorHandlerId(2);
    const auto affineTensors = makeTensorAccess(*affineModel, {"input_blob"}, outputFieldNames, true, false);

    std::vector<std::vector<float>> inputs;
    std::vector<TupleBuffer> inputBuffers;
    for (size_t buffer = 0; buffer < numBuffers; ++buffer)
    {
        std::vector<std::vector<float>> bufferInputs;
        for (size_t record = 0; record < recordsPerBuffer; ++record)
        {
            const auto index = (buffer * recordsPerBuffer) + record;
            bufferInputs.push_back(makeFloats(numFloats, static_cast<float>((index * numFloats) + 1)));
            inputs.push_back(bufferInputs.back());
        }
        inputBuffers.push_back(createInputBuffer(inputSchema, bufferInputs, SequenceNumber(buffer + 1), Timestamp((buffer + 1) * 10)));
    }

    for (const bool compiled : {false, true})
    {
        auto handler = makeBatchHandler(affineTensors, inputSchema, batchSize);

        /// Scan -> CrossBufferBatching
        auto inputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, inputSchema, MemoryLayoutType::ROW_LAYOUT);
        ScanPhysicalOperator scan(inputBufRef, toIdLists(inputSchema));
        scan.setChild(PhysicalOperator(CrossBufferBatchingPhysicalOperator(handlerId, affineTensors, toPhysicalSchema(inputSchema))));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> batchingHandlers{{handlerId, handler}};
        CompiledExecutablePipelineStage batchingStage(
            std::make_shared<Pipeline>(PhysicalOperator(scan)), batchingHandlers, engineOptions(compiled));

        /// CrossBufferBatchInferModel -> Emit
        auto outputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, outputSchema, MemoryLayoutType::ROW_LAYOUT);
        CrossBufferBatchInferModelPhysicalOperator inferModel(
            variantsOf(*affineModel), affineTensors, toPhysicalSchema(inputSchema), batchSize);
        inferModel.setChild(PhysicalOperator(EmitPhysicalOperator(OperatorHandlerId(1), outputBufRef)));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> inferenceHandlers{
            {OperatorHandlerId(1), std::make_shared<EmitOperatorHandler>()}, {handlerId, handler}};
        CompiledExecutablePipelineStage inferenceStage(
            std::make_shared<Pipeline>(PhysicalOperator(inferModel)), inferenceHandlers, engineOptions(compiled));

        auto bufMgr = BufferManager::create(
            TOTAL_MEMORY_IN_BYTES, UNPOOLED_MEMORY_FRACTION, BUFFER_ALIGNMENT, bufferSize, std::make_shared<NesDefaultMemoryAllocator>());
        folly::Synchronized<std::vector<TupleBuffer>> batches;
        MockedPipelineContext batchingPec{batches, bufMgr};
        batchingStage.start(batchingPec);
        for (auto& inputBuffer : inputBuffers)
        {
            batchingStage.execute(inputBuffer, batchingPec);
        }
        const auto batchesBeforeStop = *batches.rlock();
        batchingStage.stop(batchingPec);
        const auto emittedBatches = *batches.rlock();

        /// Sequence numbers are contiguous from 1 and watermarks never decrease.
        size_t recordsInBatches = 0;
        size_t fullBatchesBeforeStop = 0;
        Timestamp lastWatermark(0);
        for (size_t i = 0; i < emittedBatches.size(); ++i)
        {
            EXPECT_EQ(emittedBatches[i].getSequenceNumber(), SequenceNumber(i + 1)) << "(compiled=" << compiled << ")";
            EXPECT_GE(emittedBatches[i].getWatermark(), lastWatermark) << "(compiled=" << compiled << ")";
            lastWatermark = emittedBatches[i].getWatermark();
            EXPECT_LE(emittedBatches[i].getNumberOfTuples(), batchSize);
            recordsInBatches += emittedBatches[i].getNumberOfTuples();
        }
        for (const auto& batch : batchesBeforeStop)
        {
            fullBatchesBeforeStop += batch.getNumberOfTuples() == batchSize ? 1 : 0;
            EXPECT_TRUE(batch.getNumberOfTuples() == 0 || batch.getNumberOfTuples() == batchSize) << "only full batches before stop";
        }
        EXPECT_EQ(recordsInBatches, inputs.size()) << "(compiled=" << compiled << ")";
        EXPECT_EQ(fullBatchesBeforeStop, inputs.size() / batchSize) << "(compiled=" << compiled << ")";

        folly::Synchronized<std::vector<TupleBuffer>> outputBuffers;
        MockedPipelineContext inferencePec{outputBuffers, bufMgr};
        inferenceStage.start(inferencePec);
        for (auto batch : emittedBatches)
        {
            inferenceStage.execute(batch, inferencePec);
        }
        inferenceStage.stop(inferencePec);

        const auto outputs = readFloatOutputs(*outputBuffers.rlock(), outputSchema, numFloats);
        const auto blobs = readInputBlobs(*outputBuffers.rlock(), outputSchema);
        ASSERT_EQ(outputs.size(), inputs.size()) << "(compiled=" << compiled << ")";
        ASSERT_EQ(blobs.size(), inputs.size()) << "(compiled=" << compiled << ")";
        for (size_t row = 0; row < inputs.size(); ++row)
        {
            EXPECT_EQ(outputs[row], affine(inputs[row])) << "record " << row << " (compiled=" << compiled << ")";
            EXPECT_EQ(blobs[row], packFloatsToVarsized(inputs[row])) << "record " << row << " (compiled=" << compiled << ")";
        }
    }
}

/// NOLINTEND(readability-magic-numbers, readability-identifier-length, bugprone-unchecked-optional-access, fuchsia-default-arguments-declarations)

/// Cross-buffer batching under concurrency: four worker threads push buffers of three records each into one batching
/// pipeline with batch size 4, so most batches mix records of several workers and some workers wait on others to
/// commit their slots. Every record has to reach exactly one batch, the emitted sequence numbers have to be 1..n
/// without gaps, a higher sequence number must never carry a lower watermark, and every record's inference output has
/// to match its input. Compiled only.
TEST_F(InferModelPhysicalOperatorTest, CrossBufferBatchedAffineConcurrent)
{
    if (!affineModel.has_value())
    {
        GTEST_SKIP() << "Affine model unavailable in this environment";
    }

    struct Config
    {
        size_t threads;
        size_t buffersPerThread;
        size_t recordsPerBuffer;
        size_t batchSize;
    };

    /// The second configuration starts a new batch every other record, so workers race on replacing the current batch.
    /// The input buffers of a configuration come from the fixture's pool of 200 buffers.
    for (const auto& config : {Config{4, 50, 3, 4}, Config{8, 25, 8, 2}})
    {
        SCOPED_TRACE(
            fmt::format(
                "{} threads, {} buffers per thread, {} records per buffer, batch size {}",
                config.threads,
                config.buffersPerThread,
                config.recordsPerBuffer,
                config.batchSize));
        constexpr size_t numFloats = 100;
        const size_t numThreads = config.threads;
        const size_t buffersPerThread = config.buffersPerThread;
        const size_t recordsPerBuffer = config.recordsPerBuffer;
        const size_t batchSize = config.batchSize;
        const auto outputFieldNames = makeOutputFieldNames(numFloats);
        const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
        const auto handlerId = OperatorHandlerId(2);
        const auto affineTensors = makeTensorAccess(*affineModel, {"input_blob"}, outputFieldNames, true, false);

        std::vector<std::vector<float>> inputs;
        std::vector<std::vector<TupleBuffer>> threadInputBuffers(numThreads);
        for (size_t tid = 0; tid < numThreads; ++tid)
        {
            for (size_t buffer = 0; buffer < buffersPerThread; ++buffer)
            {
                const auto bufferIndex = (tid * buffersPerThread) + buffer;
                std::vector<std::vector<float>> bufferInputs;
                for (size_t record = 0; record < recordsPerBuffer; ++record)
                {
                    const auto index = (bufferIndex * recordsPerBuffer) + record;
                    bufferInputs.push_back(makeFloats(numFloats, static_cast<float>(index + 1)));
                    inputs.push_back(bufferInputs.back());
                }
                threadInputBuffers[tid].push_back(
                    createInputBuffer(inputSchema, bufferInputs, SequenceNumber(bufferIndex + 1), Timestamp((bufferIndex + 1) * 10)));
            }
        }

        auto handler = makeBatchHandler(affineTensors, inputSchema, batchSize);
        auto inputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, inputSchema, MemoryLayoutType::ROW_LAYOUT);
        ScanPhysicalOperator scan(inputBufRef, toIdLists(inputSchema));
        scan.setChild(PhysicalOperator(CrossBufferBatchingPhysicalOperator(handlerId, affineTensors, toPhysicalSchema(inputSchema))));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> batchingHandlers{{handlerId, handler}};
        CompiledExecutablePipelineStage batchingStage(
            std::make_shared<Pipeline>(PhysicalOperator(scan)), batchingHandlers, engineOptions(true));

        /// The test keeps every emitted batch, watermark-only buffer and output buffer alive, so size the pool for all of
        /// them: a batch buffer and an emitted buffer per batch, a watermark-only buffer per input buffer, and slack.
        const size_t inputBuffers = numThreads * buffersPerThread;
        const size_t pooledBuffers = (4 * ((inputBuffers * recordsPerBuffer / batchSize) + 1)) + (2 * inputBuffers) + 64;
        auto bufMgr = BufferManager::create(
            static_cast<size_t>(static_cast<double>(pooledBuffers * bufferSize) / (1 - UNPOOLED_MEMORY_FRACTION)),
            UNPOOLED_MEMORY_FRACTION,
            BUFFER_ALIGNMENT,
            bufferSize,
            std::make_shared<NesDefaultMemoryAllocator>());
        folly::Synchronized<std::vector<TupleBuffer>> batches;
        {
            MockedPipelineContext startPec{batches, bufMgr, INITIAL<WorkerThreadId>, numThreads};
            batchingStage.start(startPec);
        }

        std::barrier<> startBarrier(static_cast<int>(numThreads) + 1);
        {
            std::vector<std::jthread> threads;
            threads.reserve(numThreads);
            for (size_t tid = 0; tid < numThreads; ++tid)
            {
                threads.emplace_back(
                    [tid, numThreads, &threadInputBuffers, &batchingStage, &batches, &bufMgr, &startBarrier]()
                    {
                        MockedPipelineContext threadPec{batches, bufMgr, WorkerThreadId(tid), numThreads};
                        startBarrier.arrive_and_wait();
                        for (auto& inputBuffer : threadInputBuffers[tid])
                        {
                            batchingStage.execute(inputBuffer, threadPec);
                        }
                    });
            }
            startBarrier.arrive_and_wait();
        }
        {
            MockedPipelineContext stopPec{batches, bufMgr, INITIAL<WorkerThreadId>, numThreads};
            batchingStage.stop(stopPec);
        }

        auto emittedBatches = *batches.rlock();
        std::ranges::sort(emittedBatches, {}, [](const TupleBuffer& buffer) { return buffer.getSequenceNumber(); });
        size_t recordsInBatches = 0;
        Timestamp lastWatermark(0);
        for (size_t i = 0; i < emittedBatches.size(); ++i)
        {
            EXPECT_EQ(emittedBatches[i].getSequenceNumber(), SequenceNumber(i + 1));
            EXPECT_GE(emittedBatches[i].getWatermark(), lastWatermark);
            lastWatermark = emittedBatches[i].getWatermark();
            EXPECT_LE(emittedBatches[i].getNumberOfTuples(), batchSize);
            recordsInBatches += emittedBatches[i].getNumberOfTuples();
        }
        ASSERT_EQ(recordsInBatches, inputs.size());

        auto outputBufRef = LowerSchemaProvider::lowerSchema(bufferSize, outputSchema, MemoryLayoutType::ROW_LAYOUT);
        CrossBufferBatchInferModelPhysicalOperator inferModel(
            variantsOf(*affineModel), affineTensors, toPhysicalSchema(inputSchema), batchSize);
        inferModel.setChild(PhysicalOperator(EmitPhysicalOperator(OperatorHandlerId(1), outputBufRef)));
        std::unordered_map<OperatorHandlerId, std::shared_ptr<OperatorHandler>> inferenceHandlers{
            {OperatorHandlerId(1), std::make_shared<EmitOperatorHandler>()}, {handlerId, handler}};
        CompiledExecutablePipelineStage inferenceStage(
            std::make_shared<Pipeline>(PhysicalOperator(inferModel)), inferenceHandlers, engineOptions(true));
        folly::Synchronized<std::vector<TupleBuffer>> outputBuffers;
        MockedPipelineContext inferencePec{outputBuffers, bufMgr};
        inferenceStage.start(inferencePec);
        for (auto batch : emittedBatches)
        {
            inferenceStage.execute(batch, inferencePec);
        }
        inferenceStage.stop(inferencePec);

        /// Records of concurrent workers interleave, so compare the outputs as a multiset.
        auto outputs = readFloatOutputs(*outputBuffers.rlock(), outputSchema, numFloats);
        std::vector<std::vector<float>> expected;
        expected.reserve(inputs.size());
        for (const auto& input : inputs)
        {
            expected.push_back(affine(input));
        }
        std::ranges::sort(outputs);
        std::ranges::sort(expected);
        EXPECT_EQ(outputs, expected);

        /// Every record's model input passes through, restored from the batch's tensor.
        auto blobs = readInputBlobs(*outputBuffers.rlock(), outputSchema);
        std::vector<std::string> expectedBlobs;
        expectedBlobs.reserve(inputs.size());
        for (const auto& input : inputs)
        {
            expectedBlobs.push_back(packFloatsToVarsized(input));
        }
        std::ranges::sort(blobs);
        std::ranges::sort(expectedBlobs);
        EXPECT_EQ(blobs, expectedBlobs);
    }
}

/// Blobs shorter and longer than the model input, batched intra- and cross-buffer. The model sees each blob zero-padded
/// or truncated to its slot, while the pass-through field keeps the original blob: a short one is restored from the
/// tensor with its own length, a long one from the full copy the batch keeps of it. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, BatchedBlobsOfMismatchedSize)
{
    if (!affineModel.has_value())
    {
        GTEST_SKIP() << "Affine model unavailable in this environment";
    }
    constexpr size_t numFloats = 100;
    constexpr size_t batchSize = 4;
    const auto outputFieldNames = makeOutputFieldNames(numFloats);
    const auto [inputSchema, outputSchema] = makeSchemas(outputFieldNames);
    const auto tensors = makeTensorAccess(*affineModel, {"input_blob"}, outputFieldNames, true, false);

    std::vector<std::vector<float>> inputs;
    for (size_t row = 0; row < 10; ++row)
    {
        const size_t width = std::array{size_t{60}, size_t{100}, size_t{130}}.at(row % 3);
        inputs.push_back(makeFloats(width, static_cast<float>((row * 1000) + 1)));
    }

    for (const bool crossBuffer : {false, true})
    {
        for (const bool compiled : {false, true})
        {
            std::vector<TupleBuffer> outputBuffers;
            if (crossBuffer)
            {
                outputBuffers = runCrossBufferBatched(
                    *affineModel, tensors, inputSchema, outputSchema, {createInputBuffer(inputSchema, inputs)}, batchSize, compiled);
            }
            else
            {
                auto [pipeline, handlers] = createInferencePipeline(
                    *affineModel, inputSchema, outputSchema, {"input_blob"}, outputFieldNames, true, false, batchSize);
                CompiledExecutablePipelineStage stage(pipeline, handlers, engineOptions(compiled));
                folly::Synchronized<std::vector<TupleBuffer>> emitted;
                auto bufMgr = BufferManager::create(
                    TOTAL_MEMORY_IN_BYTES,
                    UNPOOLED_MEMORY_FRACTION,
                    BUFFER_ALIGNMENT,
                    bufferSize,
                    std::make_shared<NesDefaultMemoryAllocator>());
                MockedPipelineContext pec{emitted, bufMgr};
                auto inputBuffer = createInputBuffer(inputSchema, inputs);
                stage.start(pec);
                stage.execute(inputBuffer, pec);
                stage.stop(pec);
                outputBuffers = *emitted.rlock();
            }

            const auto outputs = readFloatOutputs(outputBuffers, outputSchema, numFloats);
            const auto blobs = readInputBlobs(outputBuffers, outputSchema);
            ASSERT_EQ(outputs.size(), inputs.size()) << "(crossBuffer=" << crossBuffer << ", compiled=" << compiled << ")";
            ASSERT_EQ(blobs.size(), inputs.size()) << "(crossBuffer=" << crossBuffer << ", compiled=" << compiled << ")";
            for (size_t row = 0; row < inputs.size(); ++row)
            {
                EXPECT_EQ(outputs[row], affine(fitToSlot(inputs[row], numFloats)))
                    << "record " << row << " (crossBuffer=" << crossBuffer << ", compiled=" << compiled << ")";
                EXPECT_EQ(blobs[row], packFloatsToVarsized(inputs[row]))
                    << "record " << row << " (crossBuffer=" << crossBuffer << ", compiled=" << compiled << ")";
            }
        }
    }
}

/// A model over four FLOAT32 fields, batched intra- and cross-buffer, once next to a pass-through id field and once as
/// the whole schema, which leaves the batch record only its placeholder. The four fields are restored from the tensor
/// and every record keeps its id. Interpreted + compiled.
TEST_F(InferModelPhysicalOperatorTest, BatchedFloatFields)
{
    if (!affine4Model.has_value())
    {
        GTEST_SKIP() << "4-field affine model unavailable in this environment";
    }
    constexpr size_t batchSize = 4;
    constexpr size_t numRecords = 11;
    const std::vector<std::string> inputNames{"f0", "f1", "f2", "f3"};
    const std::vector<std::string> outputNames{"out_0", "out_1", "out_2", "out_3"};

    std::vector<std::vector<float>> inputs;
    for (size_t row = 0; row < numRecords; ++row)
    {
        inputs.push_back(makeFloats(4, static_cast<float>((row * 10) + 1)));
    }

    for (const bool withId : {true, false})
    {
        std::vector<UnqualifiedUnboundField> inputFields;
        if (withId)
        {
            inputFields.push_back(makeField("id", DataType::Type::UINT64));
        }
        for (const auto& name : inputNames)
        {
            inputFields.push_back(makeField(name, DataType::Type::FLOAT32));
        }
        auto outputFields = inputFields;
        for (const auto& name : outputNames)
        {
            outputFields.push_back(makeField(name, DataType::Type::FLOAT32));
        }
        const auto inputSchema = inputFields | std::ranges::to<TestSchema>();
        const auto outputSchema = outputFields | std::ranges::to<TestSchema>();
        const auto tensors = makeTensorAccess(*affine4Model, inputNames, outputNames, false, false);

        for (const bool crossBuffer : {false, true})
        {
            for (const bool compiled : {false, true})
            {
                const auto context = fmt::format("(withId={}, crossBuffer={}, compiled={})", withId, crossBuffer, compiled);
                std::vector<TupleBuffer> outputBuffers;
                if (crossBuffer)
                {
                    outputBuffers = runCrossBufferBatched(
                        *affine4Model,
                        tensors,
                        inputSchema,
                        outputSchema,
                        {createFloatInputBuffer(inputSchema, inputs, withId)},
                        batchSize,
                        compiled);
                }
                else
                {
                    auto [pipeline, handlers] = createInferencePipeline(
                        *affine4Model, inputSchema, outputSchema, inputNames, outputNames, false, false, batchSize);
                    CompiledExecutablePipelineStage stage(pipeline, handlers, engineOptions(compiled));
                    folly::Synchronized<std::vector<TupleBuffer>> emitted;
                    auto bufMgr = BufferManager::create(
                        TOTAL_MEMORY_IN_BYTES,
                        UNPOOLED_MEMORY_FRACTION,
                        BUFFER_ALIGNMENT,
                        bufferSize,
                        std::make_shared<NesDefaultMemoryAllocator>());
                    MockedPipelineContext pec{emitted, bufMgr};
                    auto inputBuffer = createFloatInputBuffer(inputSchema, inputs, withId);
                    stage.start(pec);
                    stage.execute(inputBuffer, pec);
                    stage.stop(pec);
                    outputBuffers = *emitted.rlock();
                }

                size_t row = 0;
                for (auto& outBuf : outputBuffers)
                {
                    Testing::TestTupleBuffer ttb(outputSchema);
                    auto view = ttb.open(outBuf);
                    for (size_t i = 0; i < view.getNumberOfTuples(); ++i, ++row)
                    {
                        ASSERT_LT(row, numRecords) << context;
                        const auto expected = affine(inputs[row]);
                        for (size_t f = 0; f < 4; ++f)
                        {
                            EXPECT_EQ(view[i][inputNames[f]].as<float>(), inputs[row][f]) << "record " << row << " " << context;
                            EXPECT_EQ(view[i][outputNames[f]].as<float>(), expected[f]) << "record " << row << " " << context;
                        }
                        if (withId)
                        {
                            EXPECT_EQ(view[i]["id"].as<uint64_t>(), row) << context;
                        }
                    }
                }
                EXPECT_EQ(row, numRecords) << context;
            }
        }
    }
}

}
