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

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>
#include <DataTypes/DataType.hpp>
#include <Functions/LogicalFunction.hpp>
#include <Schema/Field.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Util/Logger/Formatter.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/ReflectionFwd.hpp>
#include <LogicalFunctionRegistry.hpp>

namespace NES
{

/// CROP_RESIZE(image, channels, height, width, x1, y1, x2, y2, outHeight, outWidth)
///
/// Cuts the box [x1, x2] x [y1, y2] out of an image and resizes it to outHeight x outWidth with bilinear sampling.
/// The image is a VARSIZED FLOAT32 tensor in CHW layout
// The result is a VARSIZED FLOAT32 tensor of shape [channels, outHeight, outWidth].
/// All arguments besides the image are numbers of any type and every argument must be NOT NULL.
class CropResizeLogicalFunction final
{
public:
    static constexpr std::string_view NAME = "CROP_RESIZE";
    static constexpr size_t NUM_ARGUMENTS = 10;

    explicit CropResizeLogicalFunction(std::vector<LogicalFunction> children);

    [[nodiscard]] bool operator==(const CropResizeLogicalFunction& rhs) const;

    [[nodiscard]] DataType getDataType() const;
    [[nodiscard]] LogicalFunction withInferredDataType(const Schema<Field, Unordered>& schema) const;

    [[nodiscard]] std::vector<LogicalFunction> getChildren() const;
    [[nodiscard]] CropResizeLogicalFunction withChildren(const std::vector<LogicalFunction>& children) const;

    /// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] std::string_view getType() const;
    [[nodiscard]] std::string explain(ExplainVerbosity verbosity) const;

    /// NOLINTNEXTLINE(readability-identifier-naming)
    static LogicalFunctionRegistryReturnType createCROP_RESIZE(LogicalFunctionRegistryArguments arguments);

private:
    DataType dataType;
    std::vector<LogicalFunction> children;
};

namespace detail
{
struct ReflectedCropResizeLogicalFunction
{
    std::vector<LogicalFunction> children;
};
}

template <>
struct Reflector<CropResizeLogicalFunction>
{
    Reflected operator()(const CropResizeLogicalFunction& function, const ReflectionContext& context) const;
};

template <>
struct Unreflector<CropResizeLogicalFunction>
{
    CropResizeLogicalFunction operator()(const Reflected& reflected, const ReflectionContext& context) const;
};

static_assert(LogicalFunctionConcept<CropResizeLogicalFunction>);

}

FMT_OSTREAM(NES::CropResizeLogicalFunction);
