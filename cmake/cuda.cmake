if(NOT FT_NVCC)
  message(FATAL_ERROR "FT_WITH_CUDA=ON requires nvcc. Set CUDA_HOME or CUDACXX.")
endif()
get_filename_component(nvcc_path "${FT_NVCC}" REALPATH)
get_filename_component(nvcc_dir "${nvcc_path}" DIRECTORY)
find_path(FT_CUDA_INCLUDE_DIR cuda.h REQUIRED
  HINTS "${nvcc_dir}/../include" "$ENV{CUDA_HOME}/include" "$ENV{CUDA_PATH}/include")

# Query the compiler, not the GPU on the build host. CUDA 13 no longer
# accepts targets older than sm_75. Skip architecture-specific variants.
execute_process(COMMAND "${FT_NVCC}" --list-gpu-code
  OUTPUT_VARIABLE supported COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "sm_[0-9]+([a-z]+)?" codes "${supported}")
list(FILTER codes INCLUDE REGEX "^sm_[0-9]+$")
list(TRANSFORM codes REPLACE "^sm_" "")
list(FILTER codes EXCLUDE REGEX "^[1-4][0-9]$")
list(SORT codes COMPARE NATURAL)
set(FT_COMPUTE_ARCHS "${codes}" CACHE STRING "Semicolon-separated GPU compute capabilities")
if(NOT FT_COMPUTE_ARCHS)
  message(FATAL_ERROR "No supported CUDA architectures found")
endif()
set(flags)
foreach(arch IN LISTS FT_COMPUTE_ARCHS)
  if(NOT arch IN_LIST codes)
    message(FATAL_ERROR "Unsupported CUDA architecture ${arch}. Choose from ${codes}")
  endif()
  list(APPEND flags "-gencode=arch=compute_${arch},code=sm_${arch}")
endforeach()
# Retain generic PTX for future GPUs, alongside native code for older drivers.
list(GET FT_COMPUTE_ARCHS -1 ptx)
list(APPEND flags "-gencode=arch=compute_${ptx},code=compute_${ptx}")
message(STATUS "CUDA architectures: ${FT_COMPUTE_ARCHS} plus compute_${ptx} PTX")

set(src "${PROJECT_SOURCE_DIR}/fast_rnnt/csrc/mutual_information_cuda.cu")
set(fatbin "${CMAKE_CURRENT_BINARY_DIR}/kernels.fatbin")
set(header "${CMAKE_CURRENT_BINARY_DIR}/kernels.inc")
add_custom_command(OUTPUT "${header}" BYPRODUCTS "${fatbin}"
  COMMAND "${FT_NVCC}" --fatbin --std=c++17 -I "${PROJECT_SOURCE_DIR}"
          ${flags} "${src}" -o "${fatbin}"
  COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/cmake/embed_cuda.py"
          "${fatbin}" "${header}"
  DEPENDS "${src}" fast_rnnt/csrc/mutual_information.h cmake/embed_cuda.py
  VERBATIM)

target_sources(_fast_rnnt_native PRIVATE fast_rnnt/csrc/cuda_driver.cc "${header}")
target_compile_definitions(_fast_rnnt_native PRIVATE FT_WITH_CUDA)
target_include_directories(_fast_rnnt_native PRIVATE
  "${FT_CUDA_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(_fast_rnnt_native PRIVATE ${CMAKE_DL_LIBS})
