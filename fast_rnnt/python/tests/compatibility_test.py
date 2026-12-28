# SPDX-License-Identifier: Apache-2.0
"""Independent numerical references for installed CPU and CUDA wheels."""

import sys
import unittest

import torch
import _fast_rnnt
import fast_rnnt


def reference_loss(logits, labels, mode):
    """Reachable states only, so autograd never differentiates logaddexp(-inf, -inf)."""
    scores = logits.log_softmax(-1)
    frames, symbols = logits.size(0), len(labels)
    states = {(0, 0): logits.new_zeros(())}
    for t in range(frames + 1):
        for s in range(symbols + 1):
            paths = []
            if (s, t - 1) in states:
                paths.append(states[s, t - 1] + scores[t - 1, s, 0])
            src = t if mode == "regular" else t - 1
            if src < frames and (s - 1, src) in states:
                emit = states[s - 1, src] + scores[src, s - 1, labels[s - 1]]
                if mode == "constrained":
                    emit = emit + scores[src, s, 0]
                paths.append(emit)
            if paths:
                states[s, t] = torch.logsumexp(torch.stack(paths), 0)
    return -states[symbols, frames]


def devices():
    yield torch.device("cpu")
    if fast_rnnt.with_cuda() and torch.cuda.is_available():
        yield torch.device("cuda", 0)


class TestCompatibility(unittest.TestCase):
    def test_losses_and_logits_gradients(self):
        labels = torch.tensor([[1, 2, 3], [4, 3, 1]])
        for dtype in (torch.float32, torch.float64):
            values = torch.arange(2 * 8 * 4 * 5)
            data = (((values * 19 + values**2) % 41 - 20) / 16).to(dtype)
            for mode in ("regular", "modified", "constrained"):
                for bounded in (False, True):
                    ref = data.view(2, 8, 4, 5).requires_grad_()
                    lengths = [(3, 8), (2, 5) if bounded else (3, 8)]
                    expected = torch.stack(
                        [
                            reference_loss(ref[b, :t], labels[b, :s], mode)
                            for b, (s, t) in enumerate(lengths)
                        ]
                    )
                    weights = ref.new_tensor([0.25, -1.5])
                    (grad,) = torch.autograd.grad(expected, ref, weights)
                    for device in devices():
                        with self.subTest(
                            dtype=dtype,
                            mode=mode,
                            bounded=bounded,
                            device=device,
                        ):
                            x = ref.detach().to(device).requires_grad_()
                            bounds = None
                            if bounded:
                                bounds = torch.tensor(
                                    [[0, 0, s, t] for s, t in lengths],
                                    device=device,
                                )
                            loss = fast_rnnt.rnnt_loss(
                                x,
                                labels.to(device),
                                0,
                                boundary=bounds,
                                rnnt_type=mode,
                                reduction="none",
                            )
                            loss.backward(weights.to(device))
                            torch.testing.assert_close(loss.cpu(), expected)
                            torch.testing.assert_close(x.grad.cpu(), grad)

    def test_occupancies_and_noncontiguous_inputs(self):
        # Unit weights give two equally likely paths on a 1x1 regular lattice.
        for device in devices():
            x = torch.zeros(2, 1, 4, device=device)[:, :, ::2].requires_grad_()
            y = torch.zeros(2, 2, 1, device=device, requires_grad=True)
            bounds = torch.tensor([[0, 0, 1, 1]], device=device).expand(2, 4)
            score, (dx, dy) = fast_rnnt.mutual_information_recursion(
                x, y, bounds, return_grad=True
            )
            torch.testing.assert_close(score, torch.full_like(score, 2).log())
            for occ in (dx, dy):
                torch.testing.assert_close(occ, torch.full_like(occ, 0.5))
            score.backward(score.new_tensor([2.0, -1.0]))
            for grad in (x.grad, y.grad):
                torch.testing.assert_close(grad[0], torch.ones_like(grad[0]))
                torch.testing.assert_close(
                    grad[1], torch.full_like(grad[1], -0.5)
                )

    def test_low_level_noncontiguous_workspace(self):
        # Exercise both historical entry points independently of autograd.
        for device in devices():
            px = torch.zeros(2, 1, 2, device=device)
            py = torch.zeros(2, 2, 1, device=device)
            p = torch.empty(2, 2, 4, device=device)[:, :, ::2]
            ans = _fast_rnnt.mutual_information_forward(
                px=px, py=py, boundary=None, p=p
            )
            torch.testing.assert_close(ans, torch.full_like(ans, 2).log())
            torch.testing.assert_close(p[:, 1, 1], ans)
            weights = px.new_tensor([2, 0, -1, 0])[::2]
            dx, dy = _fast_rnnt.mutual_information_backward(
                px=px, py=py, boundary=None, p=p, ans_grad=weights
            )
            for grad in (dx, dy):
                expected = px.new_tensor([1.0, -0.5]).view(2, 1, 1)
                torch.testing.assert_close(grad, expected.expand_as(grad))

    def test_low_level_validation(self):
        x = torch.zeros(1, 1, 2)
        y = torch.zeros(1, 2, 1)
        p = torch.empty(1, 2, 2)
        for invalid in (y.double(), y[:, :1], y.to("meta")):
            with self.assertRaises(ValueError):
                _fast_rnnt.mutual_information_forward(x, invalid, None, p)
        with self.assertRaises(ValueError):
            _fast_rnnt.mutual_information_forward(
                x, y, torch.tensor([[0, 0, 1, 2]]), p
            )

    @unittest.skipUnless(
        fast_rnnt.with_cuda() and torch.cuda.is_available(),
        "requires NVIDIA GPU",
    )
    def test_multitile_cuda_on_current_stream(self):
        def evaluate(x, y, bounds):
            x.requires_grad_()
            y.requires_grad_()
            out = fast_rnnt.mutual_information_recursion(x, y, bounds)
            out.sum().backward()
            return out, x.grad, y.grad

        initial = torch.cuda.current_device()
        generator = torch.Generator().manual_seed(47)
        for index in range(min(2, torch.cuda.device_count())):
            device = torch.device("cuda", index)
            stream = torch.cuda.Stream(device=device)
            for modified in (True, False):
                for dtype in (torch.float32, torch.float64):
                    x = torch.randn(
                        2,
                        35,
                        69 if modified else 70,
                        dtype=dtype,
                        generator=generator,
                    )
                    y = torch.randn(2, 36, 69, dtype=dtype, generator=generator)
                    for bounds in (
                        None,
                        torch.tensor([[0, 0, 35, 69], [2, 4, 34, 65]]),
                    ):
                        expected = evaluate(x.detach(), y.detach(), bounds)
                        with torch.cuda.stream(stream):
                            actual = evaluate(
                                x.to(device),
                                y.to(device),
                                None if bounds is None else bounds.to(device),
                            )
                            for a, b in zip(actual, expected):
                                torch.testing.assert_close(
                                    a.cpu(), b, atol=2e-4, rtol=2e-4
                                )
                        self.assertEqual(torch.cuda.current_device(), initial)


if __name__ == "__main__":
    if "--require-cuda" in sys.argv:
        sys.argv.remove("--require-cuda")
        if not fast_rnnt.with_cuda() or not torch.cuda.is_available():
            sys.exit("This check requires a CUDA wheel and an NVIDIA GPU.")
        print("fast_rnnt", fast_rnnt.__version__, "PyTorch", torch.__version__)
        print("CUDA", torch.version.cuda, "GPU", torch.cuda.get_device_name())
    unittest.main()
