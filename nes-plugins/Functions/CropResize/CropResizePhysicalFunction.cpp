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

#include <Functions/CropResizePhysicalFunction.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <DataTypes/DataType.hpp>
#include <DataTypes/VarVal.hpp>
#include <DataTypes/VariableSizedData.hpp>
#include <Functions/PhysicalFunction.hpp>
#include <Interface/Record.hpp>
#include <nautilus/function.hpp>
#include <Arena.hpp>
#include <ErrorHandling.hpp>
#include <PhysicalFunctionRegistry.hpp>

namespace NES
{
namespace detail
{
namespace
{
/// Bounds that keep every size computation far from overflowing; real images and model inputs are much smaller.
constexpr uint64_t MAX_DIMENSION = 1U << 16U;
constexpr uint64_t MAX_OUTPUT_BYTES = 1U << 30U;

/// Where one output row or column samples the input: the two neighbouring input indices and the weight of the upper one.
struct Tap
{
    uint64_t low;
    uint64_t high;
    float weight;
};

/// Sample positions for `outSize` outputs over [start, end] of an axis with `size` pixels, clamped to the axis.
std::vector<Tap> taps(const float start, const float end, const uint64_t size, const uint64_t outSize)
{
    const auto scale = (end - start) / static_cast<float>(outSize);
    const auto last = static_cast<float>(size - 1);
    std::vector<Tap> result(outSize);
    for (uint64_t i = 0; i < outSize; ++i)
    {
        const auto position = std::clamp(start + ((static_cast<float>(i) + 0.5F) * scale) - 0.5F, 0.0F, last);
        const auto low = static_cast<uint64_t>(position);
        result[i] = Tap{.low = low, .high = std::min(low + 1, size - 1), .weight = position - static_cast<float>(low)};
    }
    return result;
}

float loadFloat(const int8_t* base, const uint64_t index)
{
    float value = 0;
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) the caller checked the tensor size
    std::memcpy(&value, base + (index * sizeof(float)), sizeof(float));
    return value;
}

void storeFloat(int8_t* base, const uint64_t index, const float value)
{
    /// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) the caller allocated the tensor
    std::memcpy(base + (index * sizeof(float)), &value, sizeof(float));
}
}

uint64_t cropResizeOutputBytes(
    const uint64_t imageBytes,
    const uint64_t channels,
    const uint64_t height,
    const uint64_t width,
    const uint64_t outHeight,
    const uint64_t outWidth)
{
    for (const auto dimension : {channels, height, width, outHeight, outWidth})
    {
        if (dimension == 0 or dimension > MAX_DIMENSION)
        {
            throw InvalidTensorShape(
                "CROP_RESIZE dimensions must be between 1 and {}, but got channels={}, height={}, width={}, outHeight={}, outWidth={}",
                MAX_DIMENSION,
                channels,
                height,
                width,
                outHeight,
                outWidth);
        }
    }
    if (const auto expected = channels * height * width * sizeof(float); imageBytes != expected)
    {
        throw InvalidTensorShape(
            "CROP_RESIZE image of {}x{}x{} FLOAT32 values must have {} bytes, but has {}", channels, height, width, expected, imageBytes);
    }
    const auto outputBytes = channels * outHeight * outWidth * sizeof(float);
    if (outputBytes > MAX_OUTPUT_BYTES)
    {
        throw InvalidTensorShape(
            "CROP_RESIZE output of {}x{}x{} FLOAT32 values exceeds {} bytes", channels, outHeight, outWidth, MAX_OUTPUT_BYTES);
    }
    return outputBytes;
}

void cropResize(
    const int8_t* image,
    const uint64_t channels,
    const uint64_t height,
    const uint64_t width,
    const float x1,
    const float y1,
    const float x2,
    const float y2,
    const uint64_t outHeight,
    const uint64_t outWidth,
    int8_t* output)
{
    if (not std::isfinite(x1) or not std::isfinite(y1) or not std::isfinite(x2) or not std::isfinite(y2))
    {
        throw InvalidTensorShape("CROP_RESIZE box must be finite, but got ({}, {}, {}, {})", x1, y1, x2, y2);
    }
    const auto rows = taps(y1, y2, height, outHeight);
    const auto columns = taps(x1, x2, width, outWidth);
    for (uint64_t channel = 0; channel < channels; ++channel)
    {
        const auto plane = channel * height * width;
        const auto outPlane = channel * outHeight * outWidth;
        for (uint64_t i = 0; i < outHeight; ++i)
        {
            const auto& row = rows[i];
            for (uint64_t j = 0; j < outWidth; ++j)
            {
                const auto& column = columns[j];
                const auto topLeft = loadFloat(image, plane + (row.low * width) + column.low);
                const auto topRight = loadFloat(image, plane + (row.low * width) + column.high);
                const auto bottomLeft = loadFloat(image, plane + (row.high * width) + column.low);
                const auto bottomRight = loadFloat(image, plane + (row.high * width) + column.high);
                const auto top = ((1.0F - column.weight) * topLeft) + (column.weight * topRight);
                const auto bottom = ((1.0F - column.weight) * bottomLeft) + (column.weight * bottomRight);
                storeFloat(output, outPlane + (i * outWidth) + j, ((1.0F - row.weight) * top) + (row.weight * bottom));
            }
        }
    }
}
}

CropResizePhysicalFunction::CropResizePhysicalFunction(std::vector<PhysicalFunction> children) : children(std::move(children))
{
}

VarVal CropResizePhysicalFunction::execute(const Record& record, ArenaRef& arena) const
{
    const auto image = children[0].execute(record, arena).getRawValueAs<VariableSizedData>();
    const auto dimension = [&](const size_t index)
    { return children[index].execute(record, arena).castToType(DataType::Type::UINT64).getRawValueAs<nautilus::val<uint64_t>>(); };
    const auto coordinate = [&](const size_t index)
    { return children[index].execute(record, arena).castToType(DataType::Type::FLOAT32).getRawValueAs<nautilus::val<float>>(); };

    const auto channels = dimension(1);
    const auto height = dimension(2);
    const auto width = dimension(3);
    const auto outHeight = dimension(8);
    const auto outWidth = dimension(9);
    const auto outputBytes = nautilus::invoke(detail::cropResizeOutputBytes, image.getSize(), channels, height, width, outHeight, outWidth);

    auto output = arena.allocateVariableSizedData(outputBytes);
    nautilus::invoke(
        detail::cropResize,
        image.getContent(),
        channels,
        height,
        width,
        coordinate(4),
        coordinate(5),
        coordinate(6),
        coordinate(7),
        outHeight,
        outWidth,
        output.getContent());
    return output;
}

/// NOLINTNEXTLINE(readability-identifier-naming)
PhysicalFunctionRegistryReturnType CropResizePhysicalFunction::createCROP_RESIZE(PhysicalFunctionRegistryArguments arguments)
{
    /// The logical function already validated the argument count, so a bad count here is a lowering bug.
    PRECONDITION(
        arguments.childFunctions.size() == 10, "CROP_RESIZE requires 10 child functions, but got {}", arguments.childFunctions.size());
    return CropResizePhysicalFunction{std::move(arguments.childFunctions)};
}

}
