# MIT License
#
# Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
# Stachniss.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Mesh map library for triangular mesh representation
add_library(kiss_icp_mesh STATIC)

target_sources(kiss_icp_mesh PRIVATE
    Point.cpp
    Edge.cpp
    Triangle.cpp
    Map.cpp
    MapBuilder.cpp
    MapHelperFunctions.cpp
)

target_include_directories(kiss_icp_mesh PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>"
)

# Option to enable mesh history tracking for debugging
option(KISS_ICP_DEBUG_MESH "Enable mesh history tracking for debugging" OFF)
if(KISS_ICP_DEBUG_MESH)
    target_compile_definitions(kiss_icp_mesh PUBLIC KISS_ICP_DEBUG_MESH)
endif()

target_link_libraries(kiss_icp_mesh PUBLIC Eigen3::Eigen tsl::robin_map)

set_target_properties(kiss_icp_mesh PROPERTIES POSITION_INDEPENDENT_CODE ON)
