"""Gate G26 -- the ADC-calibration probe of a diffusion model is the input of its
first denoising step (generate.diffusion_probe_forward), built as each
decoder builds it: LLaDA = prompt + MASK_ID x gen_length, no mask; Dream =
prompt padded with config.mask_token_id, a 4-D boolean mask and position ids
when the batch is padded, "full" otherwise."""
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.harness.generate import diffusion_probe_forward  # noqa: E402
from mas.harness.llada_gen import MASK_ID                  # noqa: E402


class _Rec:
    def __init__(self, mask_token_id=None):
        self.config = SimpleNamespace(mask_token_id=mask_token_id)
        self.calls = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))
        return None


def _enc(padded):
    ids = torch.tensor([[0, 5, 6], [7, 8, 9]])
    am = torch.tensor([[0, 1, 1], [1, 1, 1]]) if padded else torch.ones(2, 3,
                                                                        dtype=torch.long)
    return {"input_ids": ids, "attention_mask": am}


def test_llada_probe_is_prompt_plus_masks():
    m = _Rec()
    diffusion_probe_forward(m, _enc(True), 4, "llada")
    (x,), k = m.calls[0]
    assert not k
    assert x.shape == (2, 7)
    assert torch.equal(x[:, :3], _enc(True)["input_ids"])
    assert bool((x[:, 3:] == MASK_ID).all())


def test_dream_probe_padded_batch():
    m = _Rec(mask_token_id=151666)
    diffusion_probe_forward(m, _enc(True), 4, "dream")
    (x, am4, tok_idx), _ = m.calls[0]
    assert bool((x[:, 3:] == 151666).all())
    assert am4.dtype == torch.bool and am4.shape == (2, 1, 7, 7)
    # the left pad of row 0 neither attends nor is attended to
    assert not bool(am4[0, 0, 0].any()) and not bool(am4[0, 0, :, 0].any())
    assert bool(am4[1].all())
    assert tok_idx[0].tolist() == [1, 0, 1, 2, 3, 4, 5]
    assert tok_idx[1].tolist() == list(range(7))


def test_dream_probe_unpadded_batch_is_full():
    m = _Rec(mask_token_id=151666)
    diffusion_probe_forward(m, _enc(False), 4, "dream")
    (x, am, tok_idx), _ = m.calls[0]
    assert am == "full" and tok_idx is None and x.shape == (2, 7)
