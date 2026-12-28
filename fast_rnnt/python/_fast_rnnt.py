# Copyright (c) 2022 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tensor ownership and dispatch for the two native recursions."""

import torch

from _fast_rnnt_native import _run, with_cuda


def _check(tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or tensor.layout != torch.strided
    ):
        raise ValueError(
            f"Expected a strided {dtype} tensor {shape} on {device}"
        )


def _dense(x):
    # A negative view can be contiguous while its storage has the opposite sign.
    if hasattr(x, "is_neg") and x.is_neg():
        x = x.resolve_neg()
    return x.contiguous()


def _recursion(px, py, boundary, p, ans_grad=None):
    B, S, T1 = px.shape
    T = py.shape[-1]
    dtype, device = px.dtype, px.device
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("fast_rnnt supports float32 and float64")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {device}")
    if device.type == "cuda" and (not with_cuda() or torch.version.hip):
        raise RuntimeError("NVIDIA CUDA support requires a CUDA-enabled build")
    if T1 not in (T, T + 1):
        raise ValueError("px must have T or T + 1 time steps")
    _check(px, (B, S, T1), dtype, device)
    _check(py, (B, S + 1, T), dtype, device)
    _check(p, (B, S + 1, T + 1), dtype, device)
    if boundary is not None:
        _check(boundary, (B, 4), torch.int64, device)
        # These coordinates address raw storage, including under python -O.
        for s0, t0, s1, t1 in boundary.tolist():
            if not (0 <= s0 <= s1 <= S and 0 <= t0 <= t1 <= T):
                raise ValueError("Boundary outside the recursion lattice")
        boundary = _dense(boundary)
    backward = ans_grad is not None
    if backward:
        _check(ans_grad, (B,), dtype, device)
    # The CUDA tile coordinates and batch/block loop use signed int.
    if p.numel() >= 2**31 - 256 and device.type == "cuda":
        raise OverflowError("CUDA recursion exceeds 32-bit indexing")

    px, py = _dense(px), _dense(py)
    work = _dense(p)
    if backward:
        ans = _dense(ans_grad)
        p_grad = (
            torch.zeros_like(work)
            if device.type == "cpu"
            else torch.empty_like(work)
        )
        allocate = (
            torch.zeros_like if boundary is not None else torch.empty_like
        )
        px_grad, py_grad = allocate(px), allocate(py)
    else:
        ans = torch.empty(B, device=device, dtype=dtype)
        p_grad = px_grad = py_grad = None

    # Keep strong references through dispatch. All allocation, copies and
    # kernel launches use the current stream of the input device.
    tensors = (px, py, boundary, work, ans, p_grad, px_grad, py_grad)
    args = (B, S, T, T1, dtype == torch.float64)
    if device.type == "cuda":
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            _run(*args, stream.cuda_stream, *tensors)
    else:
        _run(*args, None, *tensors)

    if backward:
        if ans is not ans_grad and device.type == "cuda":
            ans_grad.copy_(ans)
        return [px_grad, py_grad]
    if work is not p:
        p.copy_(work)
    return ans


def mutual_information_forward(px, py, boundary, p):
    return _recursion(px, py, boundary, p)


def mutual_information_backward(px, py, boundary, p, ans_grad):
    if ans_grad is None:
        raise TypeError("ans_grad must be a tensor")
    return _recursion(px, py, boundary, p, ans_grad)
