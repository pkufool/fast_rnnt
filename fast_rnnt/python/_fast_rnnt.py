# Copyright (c) 2022 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tensor ownership and dispatch for the two native recursions."""

import torch

from _fast_rnnt_native import _run, with_cuda


def _check(tensor, shape, dtype, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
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


class Recursion:
    """Validate once and reuse packed inputs in both passes.

    In particular, checking the boundary after the forward launch would
    force a second device synchronization before the backward launch.
    """

    def __init__(self, px, py, boundary, p):
        B, S, T1 = px.shape
        T = py.shape[-1]
        dtype, device = px.dtype, px.device
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("fast_rnnt supports float32 and float64")
        if device.type not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported device {device}")
        if device.type == "cuda" and (
            not with_cuda() or getattr(torch.version, "hip", None)
        ):
            raise RuntimeError(
                "NVIDIA CUDA support requires a CUDA-enabled build"
            )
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
        # The CUDA tile coordinates and batch/block loop use signed int.
        if device.type == "cuda" and p.numel() >= 2**31 - 256:
            raise OverflowError("CUDA recursion exceeds 32-bit indexing")
        if max(B, S, T) >= 2**31 - 1:
            raise OverflowError("Recursion dimension exceeds 32-bit indexing")

        self.px, self.py = _dense(px), _dense(py)
        self.boundary = boundary
        self.p = p
        self.work = _dense(p)
        self.args = (B, S, T, T1, dtype == torch.float64)

    def _dispatch(self, ans, p_grad=None, px_grad=None, py_grad=None):
        # All allocations and launches use the current stream on px.device.
        tensors = (
            self.px,
            self.py,
            self.boundary,
            self.work,
            ans,
            p_grad,
            px_grad,
            py_grad,
        )
        if self.px.is_cuda:
            with torch.cuda.device(self.px.device):
                stream = torch.cuda.current_stream(self.px.device)
                _run(*self.args, stream.cuda_stream, *tensors)
        else:
            _run(*self.args, None, *tensors)

    def forward(self):
        ans = self.px.new_empty((self.px.size(0),))
        self._dispatch(ans)
        if self.work is not self.p:
            self.p.copy_(self.work)
        return ans

    def backward(self, ans_grad):
        _check(ans_grad, (self.px.size(0),), self.px.dtype, self.px.device)
        ans = _dense(ans_grad)
        p_grad = (
            torch.empty_like(self.work)
            if self.px.is_cuda
            else torch.zeros_like(self.work)
        )
        allocate = (
            torch.zeros_like if self.boundary is not None else torch.empty_like
        )
        px_grad, py_grad = allocate(self.px), allocate(self.py)
        self._dispatch(ans, p_grad, px_grad, py_grad)
        if ans is not ans_grad and self.px.is_cuda:
            ans_grad.copy_(ans)
        return [px_grad, py_grad]


def mutual_information_forward(px, py, boundary, p):
    return Recursion(px, py, boundary, p).forward()


def mutual_information_backward(px, py, boundary, p, ans_grad):
    return Recursion(px, py, boundary, p).backward(ans_grad)
