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

#include <Functions/CropResizeLogicalFunction.hpp>

#include <array>
#include <cstddef>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <DataTypes/DataType.hpp>
#include <DataTypes/DataTypeProvider.hpp>
#include <Functions/LogicalFunction.hpp>
#include <Schema/Field.hpp>
#include <Schema/Schema.hpp>
#include <Schema/SchemaFwd.hpp>
#include <Serialization/LogicalFunctionReflection.hpp>
#include <Util/PlanRenderer.hpp>
#include <Util/Reflection.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <ErrorHandling.hpp>
#include <LogicalFunctionRegistry.hpp>

namespace NES
{
namespace
{
constexpr std::array<std::string_view, CropResizeLogicalFunction::NUM_ARGUMENTS> ARGUMENT_NAMES
    = {"image", "channels", "height", "width", "x1", "y1", "x2", "y2", "outHeight", "outWidth"};
}

CropResizeLogicalFunction::CropResizeLogicalFunction(std::vector<LogicalFunction> children)
    : dataType(DataTypeProvider::provideDataType(DataType::Type::VARSIZED)), children(std::move(children))
{
    INVARIANT(
        this->children.size() == NUM_ARGUMENTS,
        "CropResizeLogicalFunction requires {} children, but got {}",
        NUM_ARGUMENTS,
        this->children.size());
}

bool CropResizeLogicalFunction::operator==(const CropResizeLogicalFunction& rhs) const
{
    return children == rhs.children;
}

DataType CropResizeLogicalFunction::getDataType() const
{
    return dataType;
}

LogicalFunction CropResizeLogicalFunction::withInferredDataType(const Schema<Field, Unordered>& schema) const
{
    auto inferred = children | std::views::transform([&schema](const LogicalFunction& child) { return child.withInferredDataType(schema); })
        | std::ranges::to<std::vector>();

    for (size_t i = 0; i < inferred.size(); ++i)
    {
        const auto type = inferred[i].getDataType();
        const bool isImage = i == 0;
        if (isImage ? not type.isType(DataType::Type::VARSIZED) : not type.isNumeric())
        {
            throw DifferentFieldTypeExpected(
                "CROP_RESIZE argument '{}' must be {}, but got {}", ARGUMENT_NAMES.at(i), isImage ? "VARSIZED" : "numeric", type);
        }
        if (type.nullable)
        {
            throw DifferentFieldTypeExpected("CROP_RESIZE argument '{}' must be NOT NULL, but got {}", ARGUMENT_NAMES.at(i), type);
        }
    }
    return CropResizeLogicalFunction{std::move(inferred)};
}

std::vector<LogicalFunction> CropResizeLogicalFunction::getChildren() const
{
    return children;
}

CropResizeLogicalFunction CropResizeLogicalFunction::withChildren(const std::vector<LogicalFunction>& children) const
{
    return CropResizeLogicalFunction{children};
}

/// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
std::string_view CropResizeLogicalFunction::getType() const
{
    return NAME;
}

std::string CropResizeLogicalFunction::explain(ExplainVerbosity verbosity) const
{
    const auto explained = children | std::views::transform([verbosity](const LogicalFunction& child) { return child.explain(verbosity); });
    return fmt::format("{}({})", NAME, fmt::join(explained, ", "));
}

Reflected
Reflector<CropResizeLogicalFunction>::operator()(const CropResizeLogicalFunction& function, const ReflectionContext& context) const
{
    return context.reflect(detail::ReflectedCropResizeLogicalFunction{.children = function.getChildren()});
}

CropResizeLogicalFunction
Unreflector<CropResizeLogicalFunction>::operator()(const Reflected& reflected, const ReflectionContext& context) const
{
    auto [children] = context.unreflect<detail::ReflectedCropResizeLogicalFunction>(reflected);
    /// The shape of a serialized plan is not trusted, so a bad child count is reported rather than asserted.
    if (children.size() != CropResizeLogicalFunction::NUM_ARGUMENTS)
    {
        throw CannotDeserialize(
            "CropResizeLogicalFunction requires {} children, but got {}", CropResizeLogicalFunction::NUM_ARGUMENTS, children.size());
    }
    return CropResizeLogicalFunction{std::move(children)};
}

/// NOLINTNEXTLINE(readability-identifier-naming)
LogicalFunctionRegistryReturnType CropResizeLogicalFunction::createCROP_RESIZE(LogicalFunctionRegistryArguments arguments)
{
    /// The argument count comes straight from the user's query, so a bad count is reported rather than asserted.
    if (arguments.children.size() != NUM_ARGUMENTS)
    {
        throw InvalidQuerySyntax(
            "CROP_RESIZE(image, channels, height, width, x1, y1, x2, y2, outHeight, outWidth) takes {} arguments, but got {}",
            NUM_ARGUMENTS,
            arguments.children.size());
    }
    return CropResizeLogicalFunction{std::move(arguments.children)};
}

}
