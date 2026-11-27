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

#include <cstdint>

namespace NES
{

/// Whether the inference backend may trade numerical accuracy for speed. Maps to OpenVINO's `ov::hint::execution_mode`.
enum class InferenceExecutionMode : uint8_t
{
    /// No implicit downcasting of floating-point math, no dynamic quantization, no ACL fast math on ARM.
    /// Static int8 quantization in the model (FakeQuantize) still runs on int8 kernels.
    ACCURACY,
    /// The backend picks the fastest floating-point precision the CPU supports (bf16 on AVX512-BF16/AMX x86, f16 on
    /// ARM with fp16 arithmetic) and may quantize FullyConnected layers dynamically.
    PERFORMANCE
};

/// The floating-point precision the backend computes in, maps to `ov::hint::inference_precision`.
/// An explicit precision overrides the one the execution mode would pick.
/// bf16 and f16 fall back to f32 on CPUs that don't support them.
enum class InferencePrecision : uint8_t
{
    /// Leave it to the execution mode.
    DEFAULT,
    F32,
    BF16,
    F16
};

/// How a compiled model executes. Chosen by the optimizer (`optimizer.inference_execution_mode`,
/// `optimizer.inference_precision`) and fixed when the model is compiled during lowering.
struct InferenceOptions
{
    InferenceExecutionMode executionMode = InferenceExecutionMode::ACCURACY;
    InferencePrecision precision = InferencePrecision::DEFAULT;

    bool operator==(const InferenceOptions&) const = default;
};

}
