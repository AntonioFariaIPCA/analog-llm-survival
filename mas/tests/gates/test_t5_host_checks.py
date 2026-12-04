"""
Gate G35 -- the optimised per-step bookkeeping of T5 makes the same
decisions as the original code (kept verbatim below as PreE22).

The optimised IncoherenceCriteria.__call__ differs only in how it decides
which rows to look at: a host copy of `fired` instead of reading the device
tensor per row, one batched finished-row test instead of one per row, and no
look at a row whose next window can no longer be reached (the judge's ids()
truncates at MAX_TOK).  The judge forward, the window arithmetic and
check_row's decision are the same.

G35a  rows grown token by token as in generate() (EOS, cut, past MAX_TOK)
      give identical fired/cut/window positions under both criteria, and
      saturated rows are skipped.
"""
from __future__ import annotations

import os
import random
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.harness import incoherence as inc                        # noqa: E402
from mas.harness.incoherence import (IncoherenceCriteria, JudgeT5,   # noqa: E402
                                     MARGIN, STRIDE, WINDOW, first_cut)


class PreE22(IncoherenceCriteria):
    """__call__ / check_row of the original code (sim_src 3afeff30)."""

    def check_row(self, k, row):
        self.n_checked = getattr(self, "n_checked", 0) + 1
        text = self.decode(self.gtok, row)[0]
        c = self.judge.ids(text)
        avail = len(c) - MARGIN
        if avail < self._next[k]:
            return
        cps = [cp for cp in self.judge.checkpoints(c[:avail]) if cp[0] >= self._next[k]]
        if not cps:
            return
        end = first_cut(cps, self.tau)
        if end is not None:
            self.fired[k] = True
            self.cut[k] = end
        else:
            self._next[k] = cps[-1][0] + STRIDE

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[0]
        if self.fired is None:
            self.fired = torch.zeros(n, dtype=torch.bool, device=input_ids.device)
            self.cut, self._next = [None] * n, [WINDOW] * n
        self._steps += 1
        if self._steps % self.CHECK_EVERY:
            return self.fired
        gen = input_ids[:, self.prompt_len:]
        for k in range(n):
            if self.fired[k]:
                continue
            row = gen[k]
            if self.pad_ids and bool(torch.isin(
                    row, torch.tensor(sorted(self.pad_ids), device=row.device)).any()):
                continue
            self.check_row(k, row)
        return self.fired


class Counting(IncoherenceCriteria):
    def check_row(self, k, row):
        self.n_checked = getattr(self, "n_checked", 0) + 1
        return super().check_row(k, row)


class StandInJudge(JudgeT5):
    """The real JudgeT5.ids with a deterministic stand-in loss: 0.3 nats per
    ASCII judge token, 10.3 per byte piece of non-ASCII text."""

    def __init__(self, tok, gtok):
        self.tok, self.device = tok, "cpu"
        self.drop = set(tok.all_special_ids)
        self.gen_special = sorted(set(gtok.all_special_tokens) - {""},
                                  key=len, reverse=True)
        self.pre = tok(inc.PREFIX, add_special_tokens=False)["input_ids"]
        # "gibberish" judge tokens: byte-level pieces of non-ASCII text
        toks = tok.convert_ids_to_tokens(list(range(len(tok))))
        self.high = {i for i, t in enumerate(toks) if t and any(
            ord(ch) >= 0x80 and ch not in "\u0120\u010a" for ch in t)}

    def checkpoints(self, c):
        if len(c) < WINDOW:
            return []
        loss = torch.tensor([10.3 if t in self.high else 0.3 for t in c])
        cs = torch.cat([loss.new_zeros(1), loss.cumsum(0)])
        return [(end, float((cs[end] - cs[end - WINDOW]) / WINDOW))
                for end in range(WINDOW, len(c) + 1, STRIDE)]


def _judge():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(inc.JUDGE_ID)
        gtok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    except Exception as e:                                  # noqa: BLE001
        pytest.skip(f"tokenizers not in the HF cache: {e}")
    return StandInJudge(tok, gtok), gtok


def _rows(gtok, n_rows, length, rng):
    """Prose-like, gibberish and mixed rows, one that emits EOS early, and
    long rows that pass MAX_TOK judge tokens."""
    eos = gtok.convert_tokens_to_ids("<|im_end|>")
    pad = gtok.pad_token_id
    common = list(range(300, 3000))
    rare = list(range(100000, 140000))
    rows = []
    for r in range(n_rows):
        kind = r % 4
        if kind == 0:
            row = [rng.choice(common) for _ in range(length)]
        elif kind == 1:
            row = [rng.choice(rare) for _ in range(length)]
        elif kind == 2:
            cut = rng.randrange(200, length)
            row = ([rng.choice(common) for _ in range(cut)]
                   + [rng.choice(rare) for _ in range(length - cut)])
        else:
            e = rng.randrange(150, 400)
            row = ([rng.choice(common) for _ in range(e)] + [eos]
                   + [pad] * (length - e - 1))
        rows.append(row)
    return rows, {eos, pad}


@pytest.mark.parametrize("seed,n_rows,length,saturates",
                         [(0, 4, 1200, False), (1, 8, 4400, True)])
def test_g35a_same_decisions(seed, n_rows, length, saturates):
    from mas.harness.generate import safe_decode
    judge, gtok = _judge()
    rng = random.Random(seed)
    rows, pads = _rows(gtok, n_rows, length, rng)
    plen = 5
    prompt = [[11] * plen for _ in rows]
    old = PreE22(judge, gtok, plen, pads, 6.0, decode=safe_decode)
    new = Counting(judge, gtok, plen, pads, 6.0, decode=safe_decode)
    full = torch.tensor([p + r for p, r in zip(prompt, rows)])
    for t in range(1, length + 1):
        x = full[:, :plen + t]
        fo = old(x, None).clone()
        fn = new(x, None).clone()
        assert torch.equal(fo, fn), f"fired differs at step {t}"
        assert old.cut == new.cut and old._next == new._next, f"step {t}"
    assert new._fired_host == new.fired.tolist()
    # the test exercised every branch: a cut, an EOS row, a saturated row
    assert any(old.fired.tolist()) and not all(old.fired.tolist())
    if saturates:
        assert any(n > inc.MAX_TOK - MARGIN for n in new._next), new._next
        assert new.n_checked < old.n_checked, (new.n_checked, old.n_checked)
