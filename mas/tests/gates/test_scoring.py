"""
Gate G22 -- the teacher-forced secondary metrics (harness/scoring.py).

On a tiny randomly initialised GPT-2 (CPU, no download):
  * a continuation's log-probability equals a direct unpadded computation,
    whatever it is batched and right-padded with;
  * ARC picks argmax of summed log-prob (acc) and of log-prob per byte
    (acc_norm), and scores against the gold label;
  * perplexity is exp(total NLL / predicted tokens) over non-overlapping
    windows, every token predicted once, equal to the model's own loss.
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

transformers = pytest.importorskip("transformers")
from mas.harness import scoring as S                            # noqa: E402


class _Tok:
    """Character-level tokenizer: ids = bytes + 1, pad 0, bos 257."""
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = ([257] if add_special_tokens else []) + [b + 1 for b in
                                                        text.encode()]
        class R:
            pass
        r = R()
        r.input_ids = (torch.tensor([ids]) if return_tensors == "pt"
                       else ids)
        return r


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=258, n_positions=256, n_embd=32,
                                  n_layer=2, n_head=2)
    return transformers.GPT2LMHeadModel(cfg).eval()


def _direct(model, ctx, cont):
    ids = torch.tensor([ctx + cont])
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    return float(sum(lp[len(ctx) - 1 + k, cont[k]] for k in range(len(cont))))


def test_logprob_is_padding_invariant(model):
    tok = _Tok()
    pairs = [(tok("Question: a\nAnswer:").input_ids,
              tok(" " + c, add_special_tokens=False).input_ids)
             for c in ("x", "longer choice", "mid")]
    seqs = [c + k for c, k in pairs]
    got = S._cont_logprob(model, seqs, [len(k) for _, k in pairs], 0)
    for (c, k), g in zip(pairs, got):
        assert g == pytest.approx(_direct(model, c, k), abs=1e-4)


def test_arc_acc_and_acc_norm(model):
    tok = _Tok()
    items = [{"qid": "q1", "question": "2+2?", "choices": ["4", "five",
              "a much longer wrong answer"], "labels": ["A", "B", "C"],
              "answer": "B"}]
    row = S.score_arc(model, tok, items, batch_size=2)[0]
    ctx = tok("Question: 2+2?\nAnswer:").input_ids
    ll = [_direct(model, ctx, tok(" " + c, add_special_tokens=False).input_ids)
          for c in items[0]["choices"]]
    assert row["loglik"] == pytest.approx(ll, abs=1e-4)
    norm = [l / len((" " + c).encode()) for l, c in zip(ll, items[0]["choices"])]
    assert row["pred"] == "ABC"[max(range(3), key=norm.__getitem__)]
    assert row["acc"] == (max(range(3), key=ll.__getitem__) == 1)
    assert row["correct"] == (row["pred"] == "B")


def test_ppl_windows_cover_every_token_once(model):
    tok = _Tok()
    text = "the quick brown fox jumps over the lazy dog. " * 12
    rows = S.score_ppl(model, tok, text, batch_size=3, window=64)
    n_ids = len(text.encode())
    assert sum(r["n_tokens"] for r in rows) == n_ids
    assert sum(r["n_pred"] for r in rows) == n_ids - len(rows)
    # each window's NLL equals the model's own mean loss x predicted tokens
    ids = torch.tensor([b + 1 for b in text.encode()])
    for r in rows:
        w = ids[r["qid"] * 64:(r["qid"] + 1) * 64][None]
        with torch.no_grad():
            loss = model(w, labels=w).loss
        assert r["nll_sum"] == pytest.approx(float(loss) * r["n_pred"],
                                             rel=1e-4)
    ppl = math.exp(sum(r["nll_sum"] for r in rows)
                   / sum(r["n_pred"] for r in rows))
    assert 1 < ppl < 300
