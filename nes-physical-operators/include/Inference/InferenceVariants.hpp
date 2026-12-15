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

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <Identifiers/Identifiers.hpp>
#include <Model.hpp>

namespace NES
{

/// The models an inference operator can run and what an adaptive optimizer needs to switch between them.
struct InferenceVariants
{
    /// The operator of the logical plan, under which the optimizer finds the operator's statistics.
    OperatorId operatorId = INVALID<OperatorId>;
    CompiledModel model;
    /// The model's INFERENCE.INT8_VARIANT, with the same input and output layout.
    std::optional<CompiledModel> int8Variant;
    std::optional<double> maxConfidenceDrop;
    /// The batch size the operator currently gathers, shared with a cross-buffer batching handler. Created by the
    /// operator if null.
    std::shared_ptr<std::atomic<uint64_t>> activeBatchSize;
};

}
