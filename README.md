
This project implements a method for faster and more memory-efficient RNN-T loss computation, called `pruned rnnt`.

Note: There is also a fast RNN-T loss implementation in [k2](https://github.com/k2-fsa/k2) project, which shares the same code here. We make `fast_rnnt` a stand-alone project in case someone wants only this rnnt loss.

## How does the pruned-rnnt work ?

We first obtain pruning bounds for the RNN-T recursion using a simple joiner network that is just an addition of the encoder and decoder, then we use those pruning bounds to evaluate the full, non-linear joiner network.

The picture below display the gradients (obtained by `rnnt_loss_simple` with `return_grad=true`) of lattice nodes, at each time frame, only a small set of nodes have a non-zero gradient, which justifies the pruned RNN-T loss, i.e., putting a limit on the number of symbols per frame.

<img src="https://user-images.githubusercontent.com/5284924/158116784-4dcf1107-2b84-4c0c-90c3-cb4a02f027c9.png" width="900" height="250" />

> This picture is taken from [here](https://github.com/k2-fsa/icefall/pull/251)

## Installation

For the portable Linux x86-64 prerelease, install the PyTorch build you want
to use, then install the same wheel for either CPU or NVIDIA GPU execution.
This wheel requires glibc 2.27 or later and GIL-enabled CPython 3.9 or later.

```sh
python -m pip install fast_rnnt==1.4.0rc2
python -c "import fast_rnnt as f; print(f.__version__, f.with_cuda())"
```

`with_cuda()` reports whether the wheel contains NVIDIA kernels.
Use `torch.cuda.is_available()` to check whether PyTorch can use the GPU.

For an offline CUDA test, download the wheel, `SHA256SUMS` and
`compatibility_test.py` from the
[GitHub prerelease](https://github.com/pkufool/fast_rnnt/releases/tag/portable-v1.4.0rc2).
Copy them into one directory on the test machine. In an environment with
CUDA-enabled PyTorch installed, run the following from that directory.

```sh
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps ./fast_rnnt-1.4.0rc2-*.whl
python compatibility_test.py --require-cuda -v
```

### Wheel compatibility

- The extension uses CPython's stable ABI (`cp39-abi3`). One wheel covers
  conventional GIL-enabled CPython 3.9 and later on the same OS, CPU
  architecture and compatible system libraries. Each Python version also
  needs a supported PyTorch installation.
- PyTorch remains a Python runtime dependency. Tensor allocation, autograd
  and CUDA stream selection use its Python API. The native extension does
  not link to LibTorch or use PyTorch headers. The compatibility tests cover
  PyTorch 2.0.1 and newer releases, with float32 and float64 inputs.
- A CUDA-enabled wheel also runs CPU operations without an NVIDIA driver.
  On the first CUDA operation it loads the [NVIDIA driver](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html)
  and launches the embedded kernels on PyTorch's current stream. The wheel
  has no direct CUDA runtime library dependency. PyTorch still needs its
  own compatible runtime, and the driver must support both PyTorch and the
  packaged GPU code. No local CUDA compiler is needed to use the wheel.
- GPU coverage depends on the compiler used to build the wheel. The build
  includes native code for supported architectures from compute capability
  5.0 onward, and generic PTX for newer devices. CUDA 13 starts at 7.5.
  Building with an older toolkit can broaden driver and hardware coverage.
  PTX JIT compilation requires a driver that understands the emitted PTX.

### Building from source

Use a C++17 compiler and Python development headers. The isolated build
installs CMake and setuptools. It does not install or import PyTorch.

```sh
python -m pip wheel --no-deps . -w dist
```

By default CUDA is enabled when `nvcc` is available outside macOS. To
choose a build explicitly, run one of the following commands in a clean
build directory. CUDA builds require the toolkit headers and `nvcc`,
but no GPU. Set `CUDA_HOME` or `CUDACXX` to select the toolkit.

```sh
FT_CMAKE_ARGS="-DFT_WITH_CUDA=OFF" python -m pip wheel --no-deps . -w dist
FT_CMAKE_ARGS="-DFT_WITH_CUDA=ON" python -m pip wheel --no-deps . -w dist
```

To limit CUDA compilation, add an option such as
`-DFT_COMPUTE_ARCHS=75;80;86` inside the quoted `FT_CMAKE_ARGS` value.
List architectures in ascending order. The last one supplies the PTX target.

### Checking numerical compatibility

Run the tests in an environment with the built wheel and PyTorch installed.

```sh
python -m unittest discover -s fast_rnnt/python/tests -p '*_test.py' -v
```

The tests compare per-example losses and logits gradients with a separate
PyTorch recursion. With a CUDA device, they also check multi-tile forward and
backward passes on a non-default stream. The GitHub Actions workflows build
each wheel once and install it into separate environments. Standard hosted
runners test CPU execution even with CUDA-enabled PyTorch. To require GPU
execution, configure the repository variable `FAST_RNNT_GPU_RUNNER` with a
trusted Linux x86-64 GPU runner label. Pull requests always use hosted runners.

The CUDA 11.8 job also builds the original extension from commit `83e4637`
in a separate environment. With a GPU runner, it runs both implementations
on the same GPU under PyTorch 2.4.1 and reports the number of exact matches
and maximum absolute differences for losses, occupancies and gradients.
It checks regular, modified and constrained RNN-T with float32 and float64.
Without a GPU runner, the CUDA comparison is marked skipped and the CPU
comparison still runs. The other PyTorch versions use the independent
PyTorch reference in the test suite.

### Where to get help if I have problems with the installation ?

Please file an issue at <https://github.com/danpovey/fast_rnnt/issues>
and describe your problem there.


## Usage

### For rnnt_loss_simple

This is a simple case of the RNN-T loss, where the joiner network is just
addition.

Note: termination_symbol plays the role of blank in other RNN-T loss implementations, we call it termination_symbol as it terminates symbols of current frame.

```python
am = torch.randn((B, T, C), dtype=torch.float32)
lm = torch.randn((B, S + 1, C), dtype=torch.float32)
symbols = torch.randint(0, C, (B, S))
termination_symbol = 0

boundary = torch.zeros((B, 4), dtype=torch.int64)
boundary[:, 2] = target_lengths
boundary[:, 3] = num_frames

loss = fast_rnnt.rnnt_loss_simple(
    lm=lm,
    am=am,
    symbols=symbols,
    termination_symbol=termination_symbol,
    boundary=boundary,
    reduction="sum",
)
```

### For rnnt_loss_smoothed

The same as `rnnt_loss_simple`, except that it supports `am_only` & `lm_only` smoothing
that allows you to make the loss-function one of the form:

          lm_only_scale * lm_probs +
          am_only_scale * am_probs +
          (1-lm_only_scale-am_only_scale) * combined_probs

where `lm_probs` and `am_probs` are the probabilities given the lm and acoustic model independently.

```python
am = torch.randn((B, T, C), dtype=torch.float32)
lm = torch.randn((B, S + 1, C), dtype=torch.float32)
symbols = torch.randint(0, C, (B, S))
termination_symbol = 0

boundary = torch.zeros((B, 4), dtype=torch.int64)
boundary[:, 2] = target_lengths
boundary[:, 3] = num_frames

loss = fast_rnnt.rnnt_loss_smoothed(
    lm=lm,
    am=am,
    symbols=symbols,
    termination_symbol=termination_symbol,
    lm_only_scale=0.25,
    am_only_scale=0.0
    boundary=boundary,
    reduction="sum",
)
```

### For rnnt_loss_pruned

`rnnt_loss_pruned` can not be used alone, it needs the gradients returned by `rnnt_loss_simple/rnnt_loss_smoothed` to get pruning bounds.

```python
am = torch.randn((B, T, C), dtype=torch.float32)
lm = torch.randn((B, S + 1, C), dtype=torch.float32)
symbols = torch.randint(0, C, (B, S))
termination_symbol = 0

boundary = torch.zeros((B, 4), dtype=torch.int64)
boundary[:, 2] = target_lengths
boundary[:, 3] = num_frames

# rnnt_loss_simple can be also rnnt_loss_smoothed
simple_loss, (px_grad, py_grad) = fast_rnnt.rnnt_loss_simple(
    lm=lm,
    am=am,
    symbols=symbols,
    termination_symbol=termination_symbol,
    boundary=boundary,
    reduction="sum",
    return_grad=True,
)
s_range = 5  # can be other values
ranges = fast_rnnt.get_rnnt_prune_ranges(
    px_grad=px_grad,
    py_grad=py_grad,
    boundary=boundary,
    s_range=s_range,
)

am_pruned, lm_pruned = fast_rnnt.do_rnnt_pruning(am=am, lm=lm, ranges=ranges)

logits = model.joiner(am_pruned, lm_pruned)
pruned_loss = fast_rnnt.rnnt_loss_pruned(
    logits=logits,
    symbols=symbols,
    ranges=ranges,
    termination_symbol=termination_symbol,
    boundary=boundary,
    reduction="sum",
)
```

You can also find recipes [here](https://github.com/k2-fsa/icefall/tree/master/egs/librispeech/ASR/pruned_transducer_stateless) that uses `rnnt_loss_pruned` to train a model.


### For rnnt_loss

The `unprund rnnt_loss` is the same as `torchaudio rnnt_loss`, it produces same output as torchaudio for the same input.

```python
logits = torch.randn((B, S, T, C), dtype=torch.float32)
symbols = torch.randint(0, C, (B, S))
termination_symbol = 0

boundary = torch.zeros((B, 4), dtype=torch.int64)
boundary[:, 2] = target_lengths
boundary[:, 3] = num_frames

loss = fast_rnnt.rnnt_loss(
    logits=logits,
    symbols=symbols,
    termination_symbol=termination_symbol,
    boundary=boundary,
    reduction="sum",
)
```


## Benchmarking

The [repo](https://github.com/csukuangfj/transducer-loss-benchmarking) compares the speed and memory usage of several transducer losses, the summary in the following table is taken from there, you can check the repository for more details.

Note: As we declared above, `fast_rnnt` is also implemented in [k2](https://github.com/k2-fsa/k2) project, so `k2` and `fast_rnnt` are equivalent in the benchmarking.

|Name	               |Average step time (us) | Peak memory usage (MB)|
|--------------------|-----------------------|-----------------------|
|torchaudio          |601447                 |12959.2                |
|fast_rnnt(unpruned) |274407                 |15106.5                |
|fast_rnnt(pruned)   |38112                  |2647.8                 |
|optimized_transducer|567684                 |10903.1                |
|warprnnt_numba      |229340                 |13061.8                |
|warp-transducer     |210772                 |13061.8                |
