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

#include <InferenceRuntime.hpp>

#include <cstddef>
#include <cstring>
#include <expected>
#include <filesystem>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <OpenVINO/OpenVinoImporter.hpp>
#include <gtest/gtest.h>
#include <Inference.hpp>
#include <Model.hpp>

namespace NES
{

namespace
{

bool inferenceEnabled()
{
    static const OpenVinoImporter Importer;
    return Importer.available();
}

std::expected<CompiledModel, std::string> load(const std::string& name)
{
    auto imported = importModel(std::filesystem::path(INFERENCE_TEST_DATA) / name);
    if (!imported)
    {
        return std::unexpected(imported.error().message);
    }
    auto compiled = compileModel(*imported);
    if (!compiled)
    {
        return std::unexpected(compiled.error().message);
    }
    return std::move(*compiled);
}

std::vector<float> runInference(const CompiledModel& model, const std::vector<float>& input)
{
    InferenceRuntime runtime;
    runtime.setup(model);
    std::memcpy(runtime.getInputData(), input.data(), input.size() * sizeof(float));
    runtime.infer();

    std::vector<float> output(runtime.getOutputSize() / sizeof(float));
    std::memcpy(output.data(), runtime.getOutputData(), runtime.getOutputSize());
    return output;
}

std::vector<float> ascending(size_t count)
{
    std::vector<float> values(count);
    /// NOLINTNEXTLINE(modernize-use-ranges) std::ranges::iota not yet available in libc++
    std::iota(values.begin(), values.end(), 1.0F);
    return values;
}

}

/// `setup` caches compiled models process-wide so worker threads sharing one model do not
/// each pay the OpenVINO compile. Two runtimes over the same model must still infer
/// independently and correctly — the second one takes the cached path.
TEST(InferenceRuntimeTest, RepeatedSetupOfSameModelStaysCorrect)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    auto identity = load("tiny_identity.onnx");
    ASSERT_TRUE(identity.has_value()) << identity.error();

    const auto input = ascending(100);
    const auto first = runInference(*identity, input);
    const auto second = runInference(*identity, input);

    ASSERT_EQ(first.size(), input.size());
    EXPECT_EQ(first, input);
    EXPECT_EQ(second, first);
}

/// Guards the cache key: two different models must not resolve to the same compiled model.
TEST(InferenceRuntimeTest, DifferentModelsDoNotShareACacheEntry)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    auto identity = load("tiny_identity.onnx");
    ASSERT_TRUE(identity.has_value()) << identity.error();
    auto reduction = load("tiny_reduction.onnx");
    ASSERT_TRUE(reduction.has_value()) << reduction.error();

    const auto input = ascending(100);
    const auto identityOutput = runInference(*identity, input);
    const auto reductionOutput = runInference(*reduction, input);

    EXPECT_EQ(identityOutput.size(), 100U);
    EXPECT_EQ(reductionOutput.size(), 10U);
    EXPECT_EQ(identityOutput, input);

    /// And back again: the identity model must not have been displaced by the reduction one.
    EXPECT_EQ(runInference(*identity, input), input);
}

/// With a batch size above 1 the runtime fills the model's dynamic batch dimension: the input buffer holds the tuples
/// back to back and each tuple's result lands in the matching slot of the output buffer.
TEST(InferenceRuntimeTest, BatchedSetupInfersEveryTupleOfTheBatch)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    /// tiny_dynamic_affine.onnx: y = 2x + 1 over shape ["batch", 100].
    auto affine = load("tiny_dynamic_affine.onnx");
    ASSERT_TRUE(affine.has_value()) << affine.error();
    ASSERT_TRUE(affine->supportsBatching());

    constexpr size_t batchSize = 4;
    constexpr size_t tupleWidth = 100;
    InferenceRuntime runtime;
    runtime.setup(*affine, batchSize);
    ASSERT_EQ(runtime.getBatchSize(), batchSize);
    ASSERT_EQ(runtime.getInputSize(), batchSize * tupleWidth * sizeof(float));
    ASSERT_EQ(runtime.getOutputSize(), batchSize * tupleWidth * sizeof(float));

    const auto input = ascending(batchSize * tupleWidth);
    std::memcpy(runtime.getInputData(), input.data(), runtime.getInputSize());
    runtime.infer();

    std::vector<float> output(batchSize * tupleWidth);
    std::memcpy(output.data(), runtime.getOutputData(), runtime.getOutputSize());
    for (size_t i = 0; i < output.size(); ++i)
    {
        EXPECT_FLOAT_EQ(output[i], (2.0F * input[i]) + 1.0F) << "slot " << i / tupleWidth << ", value " << i % tupleWidth;
    }

    /// A batched runtime must not displace the unbatched entry of the same model in the model cache.
    const auto single = runInference(*affine, ascending(tupleWidth));
    ASSERT_EQ(single.size(), tupleWidth);
    EXPECT_FLOAT_EQ(single.front(), 3.0F);
}

/// `infer(input)` runs the model on memory the caller owns, as batched inference does with a batch's tensor, and leaves
/// the runtime's own input buffer alone.
TEST(InferenceRuntimeTest, InferReadsAnOutsideInput)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    auto affine = load("tiny_dynamic_affine.onnx");
    ASSERT_TRUE(affine.has_value()) << affine.error();

    constexpr size_t batchSize = 2;
    constexpr size_t tupleWidth = 100;
    InferenceRuntime runtime;
    runtime.setup(*affine, batchSize);

    std::vector<float> ownInput(batchSize * tupleWidth, -1.0F);
    std::memcpy(runtime.getInputData(), ownInput.data(), runtime.getInputSize());
    auto outsideInput = ascending(batchSize * tupleWidth);
    runtime.infer(reinterpret_cast<std::byte*>(outsideInput.data())); /// NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)

    std::vector<float> output(batchSize * tupleWidth);
    std::memcpy(output.data(), runtime.getOutputData(), runtime.getOutputSize());
    for (size_t i = 0; i < output.size(); ++i)
    {
        EXPECT_FLOAT_EQ(output[i], (2.0F * outsideInput[i]) + 1.0F) << "value " << i;
    }
    std::vector<float> ownAfter(batchSize * tupleWidth);
    std::memcpy(ownAfter.data(), runtime.getInputData(), runtime.getInputSize());
    EXPECT_EQ(ownAfter, ownInput);
}

/// An output smaller than the input is sliced per tuple: each tuple of tiny_dynamic_reduction.onnx (100 -> 10 group
/// sums) must match its unbatched result.
TEST(InferenceRuntimeTest, BatchedSetupSlicesTheOutputPerTuple)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    auto reduction = load("tiny_dynamic_reduction.onnx");
    ASSERT_TRUE(reduction.has_value()) << reduction.error();

    constexpr size_t batchSize = 3;
    constexpr size_t inputWidth = 100;
    constexpr size_t outputWidth = 10;
    InferenceRuntime runtime;
    runtime.setup(*reduction, batchSize);
    ASSERT_EQ(runtime.getInputSize(), batchSize * inputWidth * sizeof(float));
    ASSERT_EQ(runtime.getOutputSize(), batchSize * outputWidth * sizeof(float));

    std::vector<float> input(batchSize * inputWidth);
    for (size_t tuple = 0; tuple < batchSize; ++tuple)
    {
        const auto values = ascending(inputWidth);
        for (size_t i = 0; i < inputWidth; ++i)
        {
            input[(tuple * inputWidth) + i] = values[i] * static_cast<float>(tuple + 1);
        }
    }
    std::memcpy(runtime.getInputData(), input.data(), runtime.getInputSize());
    runtime.infer();

    std::vector<float> output(batchSize * outputWidth);
    std::memcpy(output.data(), runtime.getOutputData(), runtime.getOutputSize());
    for (size_t tuple = 0; tuple < batchSize; ++tuple)
    {
        const std::vector tupleInput(
            input.begin() + static_cast<std::ptrdiff_t>(tuple * inputWidth),
            input.begin() + static_cast<std::ptrdiff_t>((tuple + 1) * inputWidth));
        const std::vector tupleOutput(
            output.begin() + static_cast<std::ptrdiff_t>(tuple * outputWidth),
            output.begin() + static_cast<std::ptrdiff_t>((tuple + 1) * outputWidth));
        EXPECT_EQ(tupleOutput, runInference(*reduction, tupleInput)) << "tuple " << tuple;
    }
}

/// A model exported with a fixed batch of 1 may depend on that 1 elsewhere in its graph, so the runtime refuses to
/// widen it.
TEST(InferenceRuntimeTest, BatchedSetupRejectsFixedBatchModel)
{
    if (!inferenceEnabled())
    {
        GTEST_SKIP() << "OpenVINO import unavailable in this environment";
    }

    auto identity = load("tiny_identity.onnx");
    ASSERT_TRUE(identity.has_value()) << identity.error();
    ASSERT_FALSE(identity->supportsBatching());

    InferenceRuntime runtime;
    EXPECT_ANY_THROW(runtime.setup(*identity, 4));
}

}
