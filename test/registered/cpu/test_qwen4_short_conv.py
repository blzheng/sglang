import unittest

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


def _reference(x, weight, state, state_indices, lengths, dilation, track):
    """The eager padded-conv path of Qwen4 PLE prefill."""
    channels = x.shape[1]
    state_len = state.shape[2]
    qsl = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    row_width = int(lengths.max())
    req = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    off = torch.arange(x.shape[0]) - qsl[req]
    padded = x.new_zeros(lengths.numel(), row_width, channels)
    padded[req, off] = x
    conv_input = torch.cat(
        [state.index_select(0, state_indices).to(x.dtype), padded.transpose(1, 2)], -1
    )
    out = F.conv1d(
        conv_input, weight.to(x.dtype), dilation=dilation, groups=channels
    ).transpose(1, 2)
    cols = torch.arange(state_len)

    def gather_at(offsets):
        idx = (offsets.unsqueeze(1) + cols).unsqueeze(1).expand(-1, channels, -1)
        return conv_input.gather(2, idx).to(state.dtype)

    new_state = state.clone()
    new_state[state_indices] = gather_at(lengths)
    if track is not None:
        new_state[track[0]] = gather_at(track[1])
    return F.silu(out[req, off]), new_state, qsl, req, off


class TestQwen4VarlenConv(CustomTestCase):
    def _run(self, state_dtype, with_track):
        channels, kernel, dilation = 100, 4, 2
        state_len = (kernel - 1) * dilation
        lengths = torch.tensor([1, 3, 6, 17, 40])
        x = torch.randn(int(lengths.sum()), channels).bfloat16()
        weight = torch.randn(channels, 1, kernel).bfloat16()
        state = torch.randn(16, channels, state_len).to(state_dtype)
        state_indices = torch.tensor([3, 7, 1, 12, 5])
        track = (
            (torch.tensor([0, 9, 2, 14, 0]), torch.tensor([0, 2, 6, 10, 0]))
            if with_track
            else None
        )
        ref_out, ref_state, qsl, req, off = _reference(
            x, weight, state, state_indices, lengths, dilation, track
        )
        out = torch.ops.sgl_kernel.qwen4_varlen_conv_cpu(
            x,
            weight,
            state,
            state_indices,
            qsl,
            req,
            off,
            dilation,
            track[0] if track else None,
            track[1] if track else None,
            True,
        )
        torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        written = state_indices.tolist()
        if track is not None:
            written += [i for i in track[0].tolist() if i != 0]
        self.assertTrue(torch.equal(state[written], ref_state[written]))
        # Slot 0 is the reserved dummy slot, which the kernel never writes.
        untouched = [i for i in range(1, 16) if i not in written]
        self.assertTrue(torch.equal(state[untouched], ref_state[untouched]))

    def test_bf16_state(self):
        self._run(torch.bfloat16, with_track=False)

    def test_fp32_state_with_track(self):
        self._run(torch.float32, with_track=True)


if __name__ == "__main__":
    unittest.main()
