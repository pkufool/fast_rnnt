/**
 * @copyright
 * Copyright      2021  Xiaomi Corporation (authors: Daniel Povey)
 *
 * @copyright
 * See LICENSE for clarification regarding multiple authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef FAST_RNNT_CSRC_MUTUAL_INFORMATION_H_
#define FAST_RNNT_CSRC_MUTUAL_INFORMATION_H_

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FT_CUDA_HOSTDEV __host__ __device__
#else
#define FT_CUDA_HOSTDEV
#endif

namespace fast_rnnt {

FT_CUDA_HOSTDEV inline double LogAdd(double x, double y) {
  double diff;
  if (x < y) {
    diff = x - y;
    x = y;
  } else {
    diff = y - x;
  }
  // diff is negative.  x is now the larger one.
  if (diff - diff != 0)
    return x; // x and y are probably -inf.  Return the larger one.
  else
    return x + log1p(exp(diff));
}

// returns log(exp(x) + exp(y)).
FT_CUDA_HOSTDEV inline float LogAdd(float x, float y) {
  float diff;
  if (x < y) {
    diff = x - y;
    x = y;
  } else {
    diff = y - x;
  }
  // diff is negative.  x is now the larger one.
  if (diff - diff != 0)
    return x; // x and y are probably -inf.  Return the larger one.
  else
    // <cmath> alone does not guarantee float overloads in the global
    // namespace. Match the original CUDA and Torch headers on every host.
    return x + log1pf(expf(diff));
}

// All storage belongs to Python tensors. The CUDA driver copies this
// trivially copyable argument by value when it enqueues each kernel.
struct Recursion {
  const void *px, *py;
  const int64_t *boundary; // Optional contiguous [B,4].
  void *p, *ans;           // In backward, ans is the incoming gradient.
  void *p_grad, *px_grad, *py_grad; // Null in forward.
  int B, S, T, T1;                  // T1 is T (modified) or T + 1 (regular).
};

// Contiguous [batch, rows, cols] storage. Use wide offsets even though the
// recursion and block coordinates fit in int.
template <typename T> struct Array3 {
  T *data;
  int rows, cols;

  struct Matrix {
    T *data;
    int cols;
    FT_CUDA_HOSTDEV T *operator[](int row) const {
      return data + static_cast<int64_t>(row) * cols;
    }
  };
  FT_CUDA_HOSTDEV Matrix operator[](int batch) const {
    return {data + static_cast<int64_t>(batch) * rows * cols, cols};
  }
};

void RunCpu(const Recursion &args, bool use_double);
#ifdef FT_WITH_CUDA
void RunCuda(const Recursion &args, bool use_double, uintptr_t stream);
#endif

} // namespace fast_rnnt
#endif // FAST_RNNT_CSRC_MUTUAL_INFORMATION_H_
