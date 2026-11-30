# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#    https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(${PROJECT_SOURCE_DIR}/cmake/RuntimeRegistrationUtil.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/UnreflectionRegistrationUtil.cmake)

find_package(reflectcpp CONFIG REQUIRED)

# Logical function: contributes to the factory and the serialized plan reconstruction registries
# owned by nes-logical-operators.
add_library(crop_resize_logical_function_plugin_library STATIC CropResizeLogicalFunction.cpp)
target_link_libraries(crop_resize_logical_function_plugin_library PRIVATE nes-logical-operators reflectcpp::reflectcpp)
target_include_directories(crop_resize_logical_function_plugin_library PUBLIC include PRIVATE .)
link_plugin_library(nes-logical-operators crop_resize_logical_function_plugin_library)
add_registry_entry(LogicalFunction CropResize KEY CROP_RESIZE)
add_unreflection_entry(LogicalFunction CropResize KEY CROP_RESIZE)

# Physical function: contributes to the factory registry owned by nes-physical-operators.
add_library(crop_resize_physical_function_plugin_library STATIC CropResizePhysicalFunction.cpp)
target_link_libraries(crop_resize_physical_function_plugin_library PRIVATE nes-physical-operators)
target_include_directories(crop_resize_physical_function_plugin_library PUBLIC include PRIVATE .)
link_plugin_library(nes-physical-operators crop_resize_physical_function_plugin_library)
add_registry_entry(PhysicalFunction CropResize KEY CROP_RESIZE)

# Each generated glue translation unit includes the plugin header by basename, and the headers of
# this plugin sit one directory deeper than the plugin root that the glue picks up by itself.
foreach (registry IN ITEMS LogicalFunction LogicalFunctionUnreflection PhysicalFunction)
    get_property(glue_lib GLOBAL PROPERTY "${registry}_RUNTIME_REGISTRY_GLUE_LIB")
    target_include_directories(${glue_lib} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/Functions)
endforeach ()
