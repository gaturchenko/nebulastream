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

#include <OpenVinoRuntimeBackend.hpp>

#include <Util/Logger/Logger.hpp>
#include <ErrorHandling.hpp>
#include <InferenceOptions.hpp>
#include <Model.hpp>
#include <RuntimeBackend.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <openvino/core/model.hpp>
#include <openvino/core/shape.hpp>
#include <openvino/core/type/element_type.hpp>
#include <openvino/core/type/float16.hpp>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/properties.hpp>
#include <openvino/runtime/tensor.hpp>

namespace NES
{

namespace
{
/// How many layers of each type the CPU plugin runs at each precision, as `FullyConnected:u8=3, Softmax:f32=1`.
/// Shows whether a quantized model really runs int8 kernels: its quantized layers report `u8` or `i8`,
/// whereas a model whose FakeQuantize ops were decomposed back to f32 reports `f32` throughout.
std::string layerPrecisions(const ov::CompiledModel& compiledModel)
{
    /// Keys of the execution graph's runtime info, from OpenVINO's dev API (`ov::exec_model_info`), which is not installed.
    constexpr auto layerTypeKey = "layerType";
    constexpr auto runtimePrecisionKey = "runtimePrecision";
    std::map<std::pair<std::string, std::string>, size_t> counts;
    for (const auto& op : compiledModel.get_runtime_model()->get_ordered_ops())
    {
        const auto& info = op->get_rt_info();
        const auto layerType = info.contains(layerTypeKey) ? info.at(layerTypeKey).as<std::string>() : op->get_type_name();
        if (layerType == "Input" || layerType == "Output" || layerType == "Const")
        {
            continue;
        }
        const auto precision = info.contains(runtimePrecisionKey) ? info.at(runtimePrecisionKey).as<std::string>() : "?";
        ++counts[{layerType, precision}];
    }
    std::vector<std::string> entries;
    entries.reserve(counts.size());
    for (const auto& [layer, count] : counts)
    {
        entries.push_back(fmt::format("{}:{}={}", layer.first, layer.second, count));
    }
    return fmt::format("{}", fmt::join(entries, ", "));
}

/// The OpenVINO compile properties for `options`. Pinning stays disabled, or OpenVINO pins every worker thread that runs an
/// inference to the same core.
ov::AnyMap compileProperties(const InferenceOptions& options)
{
    ov::AnyMap properties{
        ov::hint::execution_mode(
            options.executionMode == InferenceExecutionMode::PERFORMANCE ? ov::hint::ExecutionMode::PERFORMANCE
                                                                         : ov::hint::ExecutionMode::ACCURACY),
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
        ov::hint::enable_cpu_pinning(false)};
    switch (options.precision)
    {
        case InferencePrecision::DEFAULT:
            break;
        case InferencePrecision::F32:
            properties.emplace(ov::hint::inference_precision(ov::element::f32));
            break;
        case InferencePrecision::BF16:
            properties.emplace(ov::hint::inference_precision(ov::element::bf16));
            break;
        case InferencePrecision::F16:
            properties.emplace(ov::hint::inference_precision(ov::element::f16));
            break;
    }
    return properties;
}

ov::Shape batchedInputShape(const CompiledModel& model, const size_t batchSize)
{
    ov::Shape shape(model.getInputShape().begin(), model.getInputShape().end());
    if (batchSize == 1)
    {
        return shape;
    }
    /// Only a model that declares its batch dimension as dynamic supports batched execution.
    /// A model with a fixed batch of 1 may depend on that 1 elsewhere in its graph, and a model whose input tensor
    /// shape has 1 dimension has no batch dimension at all. The optimizer does not batch such models.
    if (!model.supportsBatching())
    {
        throw NES::InferenceRuntimeFailure(
            "Cannot run model {} with batch size {}: its input shape {} has no dynamic batch dimension",
            model.getFunctionName(),
            batchSize,
            shape.to_string());
    }
    INVARIANT(
        shape.size() >= 2 && shape.front() == 1, "A dynamic batch dimension is resolved to 1 at import, got shape {}", shape.to_string());
    shape.front() = batchSize;
    return shape;
}

/// Process-wide OpenVINO runtime: one `ov::Core` and the models read from it, behind one
/// lock. The core, its cache, and the mutex share a single lifetime and are torn down together at process exit.
///
/// Every worker thread running the same operator calls `setup` with the same model, and `read_model` takes seconds
/// for a large one, so the parsed model is cached and reused across threads. A model is reshaped to its batch size
/// when it is read, so the cache holds one entry per (model, batch size).
///
/// Each worker thread still compiles its own model: a compiled model holds one graph per stream and an inference
/// locks its graph, so worker threads sharing one compiled model would run their inferences one after another.
class OpenVinoRuntime
{
public:
    static OpenVinoRuntime& instance()
    {
        static OpenVinoRuntime runtime;
        return runtime;
    }

    ov::CompiledModel compile(const CompiledModel& model, const size_t batchSize)
    {
        const std::scoped_lock lock(mutex);
        /// The options only take effect here, so the cache of read models below does not depend on them.
        return core.compile_model(getOrRead(model, batchSize), "CPU", compileProperties(model.getOptions()));
    }

private:
    OpenVinoRuntime() = default;

    std::shared_ptr<ov::Model> getOrRead(const CompiledModel& model, const size_t batchSize)
    {
        /// The payload buffer is ref-counted and shared by every copy of a model, so its address identifies the model.
        /// An entry whose `weak_ptr` locks to the same buffer is a hit, and one whose `weak_ptr` has expired
        /// belongs to a model that has been destroyed.
        const auto* payloadOwner = model.getBackendModel().modelGraph.buffer.get();
        for (auto entry = cache.begin(); entry != cache.end();)
        {
            const auto pinned = entry->payload.lock();
            if (!pinned)
            {
                entry = cache.erase(entry);
                continue;
            }
            if (pinned.get() == payloadOwner && entry->batchSize == batchSize)
            {
                return entry->model;
            }
            ++entry;
        }

        const auto& backendModel = model.getBackendModel();
        const auto modelGraphBytes = backendModel.modelGraphView();
        /// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) byte-to-text for OpenVINO XML payload
        const std::string modelXml(reinterpret_cast<const char*>(modelGraphBytes.data()), modelGraphBytes.size());
        const auto modelWeightsBytes = backendModel.modelWeightsView();
        std::vector<std::uint8_t> modelBin(modelWeightsBytes.size());
        std::ranges::transform(modelWeightsBytes, modelBin.begin(), [](std::byte value) { return static_cast<std::uint8_t>(value); });

        const auto modelInputShape = batchedInputShape(model, batchSize);
        ov::Tensor weights(ov::element::u8, {modelBin.size()});
        if (!modelBin.empty())
        {
            std::memcpy(weights.data<std::uint8_t>(), modelBin.data(), modelBin.size());
        }

        auto openVinoModel = core.read_model(modelXml, weights);
        openVinoModel->reshape(modelInputShape);

        cache.push_back(CacheEntry{.payload = backendModel.modelGraph.buffer, .batchSize = batchSize, .model = openVinoModel});
        return openVinoModel;
    }

    struct CacheEntry
    {
        /// NOLINTNEXTLINE(modernize-avoid-c-arrays) mirrors the model payload's array buffer
        std::weak_ptr<const std::byte[]> payload;
        size_t batchSize;
        std::shared_ptr<ov::Model> model;
    };

    ov::Core core;
    std::mutex mutex;
    std::vector<CacheEntry> cache;
};
}

RuntimeMetadata OpenVinoRuntimeBackend::setup(const CompiledModel& model, const size_t batchSize)
{
    compiledModel = OpenVinoRuntime::instance().compile(model, batchSize);
    NES_DEBUG(
        "Compiled model {} with batch size {}, execution mode {}, inference precision {}, layer precisions: {}",
        model.getFunctionName(),
        batchSize,
        compiledModel.get_property(ov::hint::execution_mode.name()).as<std::string>(),
        compiledModel.get_property(ov::hint::inference_precision.name()).as<std::string>(),
        layerPrecisions(compiledModel));

    inferRequest = compiledModel.create_infer_request();
    inputElementType = compiledModel.input(0).get_element_type();
    inputShape = compiledModel.input(0).get_shape();
    outputElementType = compiledModel.output(0).get_element_type();
    outputShape = compiledModel.output(0).get_shape();
    /// When other element types are supported, use inputElementType.size()/outputElementType.size() instead of sizeof(float).
    requiredInputSize = sizeof(float) * ov::shape_size(inputShape);
    requiredOutputSize = sizeof(float) * ov::shape_size(outputShape);

    /// Batched tuples are read back by slicing the output into `batchSize` equal parts, which only holds if the output
    /// grew by exactly the batch size along its leading dimension.
    if (batchSize > 1 && (outputShape.empty() || outputShape.front() != batchSize || requiredOutputSize != batchSize * model.outputSize()))
    {
        throw NES::InferenceRuntimeFailure(
            "Cannot run model {} with batch size {}: its output shape {} does not have a leading batch dimension of {}",
            model.getFunctionName(),
            batchSize,
            outputShape.to_string(),
            batchSize);
    }

    return RuntimeMetadata{
        .inputShape = std::vector<size_t>(inputShape.begin(), inputShape.end()),
        .nDim = inputShape.size(),
        .functionName = model.getFunctionName(),
        .inputSize = requiredInputSize,
        .outputSize = requiredOutputSize};
}

void OpenVinoRuntimeBackend::infer(std::byte* inputBuffer, size_t inputBufferSize, std::byte* outputBuffer, size_t outputBufferSize)
{
    if (inputBufferSize < requiredInputSize)
    {
        throw NES::InferenceRuntimeFailure(
            "Model Execution failed. Buffer capacity {} B is insufficient for model input size {} B", inputBufferSize, requiredInputSize);
    }

    if (outputBufferSize < requiredOutputSize)
    {
        throw NES::InferenceRuntimeFailure(
            "Model Execution failed. Buffer capacity {} B is insufficient for model output size {} B",
            outputBufferSize,
            requiredOutputSize);
    }

    const ov::Tensor inputTensor(inputElementType, inputShape, inputBuffer);
    inferRequest.set_input_tensor(inputTensor);

    const ov::Tensor outputTensor(outputElementType, outputShape, outputBuffer);
    inferRequest.set_output_tensor(0, outputTensor);

    inferRequest.infer();
}
}
