// SPDX-License-Identifier: Apache-2.0
#include "fast_rnnt/csrc/mutual_information.h"

#include <cuda.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fast_rnnt {
namespace {
#include "kernels.inc"

// Loading the driver only on the first CUDA call lets CPU-only machines use
// this same wheel. The driver and its modules live for the context lifetime.
template <class Fn> Fn Load(const char *name) {
#ifdef _WIN32
  static auto library =
      LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  auto symbol = library ? GetProcAddress(library, name) : nullptr;
#else
  static auto library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  auto symbol = library ? dlsym(library, name) : nullptr;
#endif
  if (!symbol)
    throw std::runtime_error(
        std::string("Cannot load NVIDIA driver function ") + name);
  return reinterpret_cast<Fn>(symbol);
}

void Check(CUresult result, const char *operation) {
  if (result == CUDA_SUCCESS)
    return;
  static auto describe = Load<decltype(&cuGetErrorString)>("cuGetErrorString");
  const char *reason = nullptr;
  describe(result, &reason);
  throw std::runtime_error(std::string(operation) + ": " +
                           (reason ? reason : "unknown CUDA driver error") +
                           " (" + std::to_string(result) + ")");
}

// PyTorch initializes the context before we get here. Handles must never be
// reused across devices or distinct contexts on the same device.
CUfunction Function(bool backward, bool use_double) {
  static auto current = Load<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
  static auto load = Load<decltype(&cuModuleLoadData)>("cuModuleLoadData");
  static auto find =
      Load<decltype(&cuModuleGetFunction)>("cuModuleGetFunction");
  CUcontext context = nullptr;
  Check(current(&context), "cuCtxGetCurrent");
  if (!context)
    throw std::runtime_error("No current CUDA context");

  struct Module {
    CUmodule handle = nullptr;
    CUfunction kernels[4] = {};
  };
  static std::mutex mutex;
  static std::unordered_map<CUcontext, Module> modules;
  std::lock_guard<std::mutex> lock(mutex);
  auto &module = modules[context];
  if (!module.handle)
    Check(load(&module.handle, kKernels), "Loading fast_rnnt CUDA kernels");
  const char *names[] = {"forward_f32", "forward_f64", "backward_f32",
                         "backward_f64"};
  int index = 2 * backward + use_double;
  auto &fn = module.kernels[index];
  if (!fn)
    Check(find(&fn, module.handle, names[index]), names[index]);
  return fn;
}
} // namespace

void RunCuda(const Recursion &args, bool use_double, uintptr_t stream) {
  static auto launch = Load<decltype(&cuLaunchKernel)>("cuLaunchKernel");
  const bool backward = args.p_grad != nullptr;
  CUfunction fn = Function(backward, use_double);
  int count = args.S / 32 + args.T / 32 + 1;
  Recursion params = args;
  for (int i = 0; i < count; ++i) {
    int iter = backward ? count - 1 - i : i;
    void *arguments[] = {&params, &iter};
    Check(launch(fn, 256, 1, 1, 128, 1, 1, 0,
                 reinterpret_cast<CUstream>(stream), arguments, nullptr),
          "Launching fast_rnnt CUDA kernel");
  }
}
} // namespace fast_rnnt
