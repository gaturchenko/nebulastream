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
#include <vector>
#include <DataTypes/VarVal.hpp>
#include <Functions/PhysicalFunction.hpp>
#include <Interface/Record.hpp>
#include <Arena.hpp>
#include <PhysicalFunctionRegistry.hpp>

namespace NES
{

class CropResizePhysicalFunction final
{
public:
    explicit CropResizePhysicalFunction(std::vector<PhysicalFunction> children);
    [[nodiscard]] VarVal execute(const Record& record, ArenaRef& arena) const;

    /// NOLINTNEXTLINE(readability-identifier-naming)
    static PhysicalFunctionRegistryReturnType createCROP_RESIZE(PhysicalFunctionRegistryArguments arguments);

private:
    std::vector<PhysicalFunction> children;
};

namespace detail
{
/// Validates the shapes and returns the size of the output tensor in bytes; throws InvalidTensorShape otherwise.
uint64_t
cropResizeOutputBytes(uint64_t imageBytes, uint64_t channels, uint64_t height, uint64_t width, uint64_t outHeight, uint64_t outWidth);

/// Resamples the box of a FLOAT32 CHW image into `output`, which must hold channels x outHeight x outWidth FLOAT32 values.
/// Neither pointer needs to be aligned. Expects shapes that passed cropResizeOutputBytes.
void cropResize(
    const int8_t* image,
    uint64_t channels,
    uint64_t height,
    uint64_t width,
    float x1,
    float y1,
    float x2,
    float y2,
    uint64_t outHeight,
    uint64_t outWidth,
    int8_t* output);
}

static_assert(PhysicalFunctionConcept<CropResizePhysicalFunction>);

}
