# SPDX-License-Identifier: Apache-2.0
"""Compare original and portable fast_rnnt in separate Python processes."""

import argparse
from pathlib import Path

import numpy as np
import torch

import _fast_rnnt
import fast_rnnt as f


def evaluate(device):
    torch.manual_seed(139)
    torch.set_num_threads(1)
    outputs = {}
    for dtype in (torch.float32, torch.float64):
        # Span multiple 32x32 tiles. The extra padded frame keeps the old
        # modified backward kernel's read at t_end within allocated storage.
        am = torch.randn(3, 70, 12, dtype=dtype).to(device).requires_grad_()
        lm = torch.randn(3, 36, 12, dtype=dtype).to(device).requires_grad_()
        labels = torch.randint(1, 12, (3, 35)).to(device)
        bounds = torch.tensor(
            [[0, 0, 35, 69], [0, 0, 32, 64], [0, 0, 7, 19]], device=device
        )
        for mode in ("regular", "modified", "constrained"):
            kw = dict(
                symbols=labels,
                termination_symbol=0,
                boundary=bounds,
                rnnt_type=mode,
                return_grad=True,
                reduction="none",
                delay_penalty=0.025,
            )
            simple = f.rnnt_loss_simple(am=am, lm=lm, **kw)
            ranges = f.get_rnnt_prune_ranges(*simple[1], bounds, 4)
            a, l = f.do_rnnt_pruning(am, lm, ranges)
            pruned = (a + l).detach().requires_grad_()
            full = (am[:, :, None] + lm[:, None]).detach().requires_grad_()
            cases = {
                "simple": (simple, (am, lm)),
                "smoothed": (
                    f.rnnt_loss_smoothed(am=am, lm=lm, **kw),
                    (am, lm),
                ),
                "pruned": (
                    f.rnnt_loss_pruned(pruned, ranges=ranges, **kw),
                    (pruned,),
                ),
                "full": (f.rnnt_loss(full, **kw), (full,)),
            }
            for family, ((loss, (dx, dy)), inputs) in cases.items():
                prefix = f"{dtype}/{mode}/{family}"
                values = {"loss": loss, "px": dx.clone(), "py": dy.clone()}
                weights = loss.new_tensor([1.0, -2.0, 0.5])
                grads = torch.autograd.grad(loss, inputs, weights)
                names = ("am", "lm") if len(inputs) == 2 else ("logits",)
                values.update(zip(names, grads))
                for name, value in values.items():
                    key = f"{prefix}/{name}"
                    if (
                        value.device.type != device
                        or not torch.isfinite(value).all()
                    ):
                        raise AssertionError(
                            f"Invalid {device} output for {key}"
                        )
                    outputs[key] = value.detach().cpu().numpy()
    return outputs


def compare(actual, expected, device):
    if set(actual) != set(expected):
        raise AssertionError("Different sets of outputs")
    maxima = {"loss": 0.0, "occupancy": 0.0, "gradient": 0.0}
    exact = 0
    for key, value in actual.items():
        ref = expected[key]
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise AssertionError(f"Output shape or dtype changed for {key}")
        name = key.split("/")[-1]
        kind = {"loss": "loss", "px": "occupancy", "py": "occupancy"}.get(
            name, "gradient"
        )
        maxima[kind] = max(maxima[kind], float(np.abs(value - ref).max()))
        exact += int(np.array_equal(value, ref))
        rtol, atol = (
            (1e-5, 1e-6) if value.dtype == np.float32 else (1e-10, 1e-12)
        )
        if device == "cpu":
            rtol = atol = 0.0
        np.testing.assert_allclose(
            value, ref, rtol=rtol, atol=atol, err_msg=key
        )
    print(f"{device}: {len(actual)} tensors passed, {exact} exactly equal")
    print("Maximum absolute differences", maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    # A missing PYTHONPATH must never compare the wheel to itself.
    if args.record == hasattr(_fast_rnnt, "Recursion"):
        raise RuntimeError(f"Unexpected implementation: {_fast_rnnt.__file__}")
    print(torch.__version__, f.__file__, _fast_rnnt.__file__)
    if args.device == "cuda":
        if not torch.cuda.is_available() or not f.with_cuda():
            raise RuntimeError("CUDA comparison requires a working NVIDIA GPU")
        print(torch.cuda.get_device_name(), torch.version.cuda)
    results = evaluate(args.device)
    if args.record:
        np.savez(args.path, **results)
    else:
        with np.load(args.path, allow_pickle=False) as reference:
            compare(results, reference, args.device)
