# SPDX-License-Identifier: Apache-2.0
"""Compile the pre-port extension without changing its kernels or bindings."""

import shutil
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def compile_reference(root, output):
    package = root / "fast_rnnt"
    build = output.parent / "reference-build"
    build.mkdir(exist_ok=True)
    sources = []
    # The original CMake build also uses C++ for host-only .cu files.
    for source in (
        package / "csrc/mutual_information_cpu.cu",
        package / "python/csrc/fast_rnnt.cu",
        package / "python/csrc/mutual_information.cu",
    ):
        cpp = build / source.with_suffix(".cpp").name
        shutil.copyfile(source, cpp)
        sources.append(str(cpp))

    flags = []
    if torch.version.cuda:
        sources.append(str(package / "csrc/mutual_information_cuda.cu"))
        flags = ["-DFT_WITH_CUDA", "-include", "cuda_runtime.h"]
    module = load(
        name="_fast_rnnt",
        sources=sources,
        extra_include_paths=[str(root)],
        extra_cflags=flags,
        extra_cuda_cflags=["-DFT_WITH_CUDA", "-O2"],
        build_directory=str(build),
        verbose=True,
    )
    if module.with_cuda() != bool(torch.version.cuda):
        raise RuntimeError("Reference backend does not match PyTorch")
    shutil.copytree(package / "python/fast_rnnt", output / "fast_rnnt")
    shutil.copy(module.__file__, output)


if __name__ == "__main__":
    compile_reference(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
