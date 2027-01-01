# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/batch_invariant_ops/test_batch_invariance.py

import unittest

import paddle

from fastdeploy.model_executor.layers.batch_invariant_ops import (
    set_batch_invariant_mode,
)


class TestBatchInvariantForMean(unittest.TestCase):
    def setUp(self):
        """
        Initialize the test environment
        """
        device = "gpu" if paddle.is_compiled_with_cuda() else "cpu"
        paddle.set_device(device)

    def test_batch_invariance(self, B: int = 2048, D: int = 4096, dtype=paddle.float32):
        a = paddle.linspace(-100, 100, B * D, dtype=dtype).reshape(B, D)

        # Method 1: Mean reduction over last axis (batch size 1)
        out1 = paddle.mean(a[:1], axis=-1)

        # Method 2: Mean reduction over last axis (full batch)
        out2 = paddle.mean(a, axis=-1)[:1]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item() == 0, diff

    def run_iters(self, iters=10, ass=False):
        for dtype in [paddle.float32, paddle.bfloat16]:
            is_deterministic = True
            difflist = []
            for i in range(iters):
                isd, df = self.test_batch_invariance(dtype=dtype)
                is_deterministic = is_deterministic and isd
                difflist.append(df)
            print(
                f"Batch Deterministic: {is_deterministic} run-to-run max/min/diff {max(difflist)}/{min(difflist)}/{max(difflist)-min(difflist)} for {dtype} in {iters} iterations"
            )
            if ass:
                assert max(difflist) == 0

    def test_case(self):
        # Test with standard Paddle (likely to show differences)
        print("Standard Paddle:")
        with set_batch_invariant_mode(False):
            self.run_iters(ass=False)
        # Test with batch-invariant operations
        print("\nBatch-Invariant Mode:")
        with set_batch_invariant_mode(True):
            self.run_iters(ass=True)

    def test_fp16_no_block_overflow(self):
        """FP16 inputs whose 1024-element block sum exceeds 65504 must not overflow."""
        if not paddle.is_compiled_with_cuda():
            self.skipTest("CUDA is required for Triton mean_dim kernel")
        with set_batch_invariant_mode(True):
            for n in (1023, 1024, 1025):
                x = paddle.full([4, n], 100.0, dtype=paddle.float16)
                out = paddle.mean(x, axis=-1)
                self.assertEqual(out.dtype, paddle.float16)
                self.assertTrue(bool(paddle.all(paddle.isfinite(out)).item()), f"Non-finite FP16 mean for N={n}")
                diff = (out.astype("float32") - 100.0).abs().max().item()
                self.assertEqual(diff, 0.0, f"Unexpected FP16 mean error for N={n}: diff={diff}")

    def test_fp16_opposite_sign_blocks_no_nan(self):
        """Opposite-sign FP16 blocks whose partial sums exceed 65504 must cancel to 0, not NaN."""
        if not paddle.is_compiled_with_cuda():
            self.skipTest("CUDA is required for Triton mean_dim kernel")
        pos = paddle.full([2, 1024], 100.0, dtype=paddle.float16)
        neg = paddle.full([2, 1024], -100.0, dtype=paddle.float16)
        x = paddle.concat([pos, neg], axis=-1)
        with set_batch_invariant_mode(True):
            out = paddle.mean(x, axis=-1)
        self.assertEqual(out.dtype, paddle.float16)
        self.assertTrue(bool(paddle.all(paddle.isfinite(out)).item()), f"Expected finite mean, got {out}")
        self.assertEqual(out.astype("float32").abs().max().item(), 0.0)

    def test_fp16_dtype_override_forwarded(self):
        """mean_batch_invariant must honor explicit dtype=paddle.float32 on single-axis calls."""
        if not paddle.is_compiled_with_cuda():
            self.skipTest("CUDA is required for Triton mean_dim kernel")
        x = paddle.full([2, 1024], 100.0, dtype=paddle.float16)
        with set_batch_invariant_mode(True):
            out_int_axis = paddle.mean(x, axis=-1, dtype=paddle.float32)
            out_list_axis = paddle.mean(x, axis=[-1], dtype=paddle.float32)
        self.assertEqual(out_int_axis.dtype, paddle.float32)
        self.assertEqual(out_list_axis.dtype, paddle.float32)
        self.assertEqual((out_int_axis - 100.0).abs().max().item(), 0.0)
        self.assertEqual((out_list_axis - 100.0).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
    """
    Standard Paddle:
    Batch Deterministic: False run-to-run max/min/diff 7.62939453125e-06/7.62939453125e-06/0.0 for paddle.float32 in 10 iterations
    Batch Deterministic: True run-to-run max/min/diff 0.0/0.0/0.0 for paddle.bfloat16 in 10 iterations

    Batch-Invariant Mode:
    Batch Deterministic: True run-to-run max/min/diff 0.0/0.0/0.0 for paddle.float32 in 10 iterations
    Batch Deterministic: True run-to-run max/min/diff 0.0/0.0/0.0 for paddle.bfloat16 in 10 iterations
    """
