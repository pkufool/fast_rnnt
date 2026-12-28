cmake_minimum_required(VERSION 3.26)
project(fast_rnnt LANGUAGES CXX)
set(FT_VERSION "1.4.0rc1")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Please configure in a separate build directory")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(PYTHON_EXECUTABLE)
  set(Python3_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter Development.SABIModule)
option(FT_BUILD_TESTS "Enable Python tests" ON)

# The host code is always pure C++. Only nvcc's device output is packaged.
find_program(FT_NVCC nvcc HINTS "$ENV{CUDA_HOME}/bin" "$ENV{CUDA_PATH}/bin")
if(DEFINED ENV{CUDACXX} AND NOT "$ENV{CUDACXX}" STREQUAL "")
  set(FT_NVCC "$ENV{CUDACXX}")
endif()
set(default_cuda OFF)
if(FT_NVCC AND NOT APPLE)
  set(default_cuda ON)
endif()
option(FT_WITH_CUDA "Embed NVIDIA GPU kernels" ${default_cuda})

Python3_add_library(_fast_rnnt_native MODULE USE_SABI 3.9 WITH_SOABI
  fast_rnnt/python/csrc/fast_rnnt.cc
  fast_rnnt/csrc/mutual_information_cpu.cc)
target_include_directories(_fast_rnnt_native PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_features(_fast_rnnt_native PRIVATE cxx_std_17)
set_target_properties(_fast_rnnt_native PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/$<0:>")

if(FT_WITH_CUDA)
  include(cmake/cuda.cmake)
endif()
add_custom_target(_fast_rnnt DEPENDS _fast_rnnt_native)

if(FT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(fast_rnnt/python/tests)
endif()
