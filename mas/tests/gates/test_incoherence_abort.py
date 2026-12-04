"""
Gate G28 -- the online gibberish stop T5.

Pins, on CPU with a scripted judge (no SmolLM2 needed):
  (a) off by default, and off means bit-identical (run_id, variant, record);
  (b) the window/threshold logic fires exactly when a window's mean judge NLL
      exceeds tau (strictly), and not before that window has been scored;
  (c) the termination label is `incoherence_abort` and scoring on abort is the
      T2 rule (extraction cascade without the last-number fallback);
  (d) the online stop reproduces the offline replay's cut points
      (paper/scripts/t5_replay.py window arithmetic, first window above tau);
  (e) `incoherence_abort_rate` is in the metrics (None when off).
"""
from __future__ import annotations

import inspect
import math
import os
import re
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.harness import incoherence as inc                        # noqa: E402
from mas.harness.incoherence import (IncoherenceCriteria, JudgeT5,   # noqa: E402
                                     MARGIN, STRIDE, TAU, WINDOW,
                                     first_cut, spec)
from mas.harness.runner import RunConfig, run_id_for, variant_fields, variant_tag  # noqa: E402
from mas.noise.primitives import Preset                           # noqa: E402

PRESETS = os.path.join(MAS, "configs", "presets")
PLEN = 3
V = 50


# ------------------------------------------------------------ scripted judge
class _Out:
    def __init__(self, logits):
        self.logits = logits


class _FakeLM:
    """Stands in for SmolLM2: the loss at answer position i is exactly
    `losses[i]` nats (a one-hot-ish logit vector solved for it)."""

    def __init__(self, losses, n_pre):
        self.losses, self.n_pre = losses, n_pre

    def __call__(self, input_ids):
        ids = input_ids[0]
        lg = torch.zeros(1, len(ids), V)
        for j in range(len(ids) - 1):
            i = j + 1 - self.n_pre            # answer index predicted at j
            if i < 0:
                continue
            l = self.losses[i]
            a = -math.log((math.exp(l) - 1) / (V - 1))   # loss = l for target
            lg[0, j, int(ids[j + 1])] = a
        return _Out(lg)


class ScriptedJudge(JudgeT5):
    """Real JudgeT5.checkpoints arithmetic over scripted per-token losses;
    'text' is a space-separated list of ints (its own judge ids)."""

    def __init__(self, losses):
        self.device = "cpu"
        self.pre = [1, 2]
        self.model = _FakeLM(losses, len(self.pre))

    def ids(self, text):
        return [int(t) + 3 for t in text.split()]


def _decode(_tok, row):
    return " ".join(str(int(t)) for t in row.tolist()), 0


def _ids(n):
    return [i % 40 for i in range(n)]


def _drive(losses, n_tokens, tau=TAU, judge=None, eos_at=None, pad=frozenset({49})):
    """Grow one answer a token at a time exactly as generate() would; return
    (step_index_fired or None, cut, criteria)."""
    judge = judge or ScriptedJudge(losses)
    crit = IncoherenceCriteria(judge, None, PLEN, set(pad), tau, decode=_decode)
    toks = _ids(n_tokens)
    if eos_at is not None:
        toks[eos_at] = 49
    prompt = [7] * PLEN
    for t in range(1, n_tokens + 1):
        x = torch.tensor([prompt + toks[:t]])
        f = crit(x, None)
        if bool(f[0]):
            return t, crit.cut[0], crit
    return None, None, crit


def _replay_checkpoints(losses):
    """t5_replay.py's window arithmetic, verbatim, on scripted losses."""
    loss = torch.tensor(losses, dtype=torch.float32)
    c = len(losses)
    cs = torch.cat([loss.new_zeros(1), loss.cumsum(0)])
    cps = []
    if c >= inc.WINDOW:
        for end in range(inc.WINDOW, c + 1, inc.STRIDE):
            cps.append((end, float((cs[end] - cs[end - inc.WINDOW]) / inc.WINDOW)))
    return cps


def _script(n, jump_at, lo=3.0, hi=9.0):
    return [lo if i < jump_at else hi for i in range(n)]


# ------------------------------------------------- pinned constants
def test_constants_match_the_preregistered_rule():
    assert (WINDOW, STRIDE, TAU) == (128, 32, 6.0)
    assert inc.JUDGE_ID == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert inc.PREFIX == "Text:\n" and inc.MAX_TOK == 4096
    assert spec() == "t5:HuggingFaceTB/SmolLM2-360M-Instruct:w128:s32:tau6"
    assert spec(6) == spec(6.0) and spec(5.5).endswith("tau5.5")


# ------------------------------------------------------------------ (a) off
def _preset(name="digital"):
    return Preset.from_yaml(os.path.join(PRESETS, f"{name}.yaml"))


def _cfg(**kw):
    base = dict(model_id="m", model_short="qwen35_4b", preset=_preset(),
                seed=0, age="fresh", cadence=None, layer="M")
    base.update(kw)
    return RunConfig(**base)


def test_off_by_default_and_run_id_unchanged():
    c = _cfg()
    assert c.incoherence == ""
    assert "incoherence" not in c.variant
    assert variant_fields() == variant_fields(incoherence="")
    assert variant_tag() == ""
    assert c.run_id == _cfg(incoherence="").run_id
    assert c.run_id == run_id_for("M", "qwen35_4b", "digital", "fresh", None, 0,
                                  variant="")


def test_arming_changes_the_run_id_only():
    on = _cfg(incoherence=spec(6))
    assert on.variant == {"incoherence": spec(6)}
    assert on.run_id != _cfg().run_id
    assert on.run_id != _cfg(incoherence=spec(5)).run_id     # tau is hashed


def test_generate_is_inert_when_off():
    """The judge, the criterion and every T5 record field sit behind
    `judge_t5 is not None`; the T2 criterion list is otherwise unchanged."""
    from mas.harness import generate
    src = inspect.getsource(generate.run_one)
    assert re.search(r"judge_t5, t5_tau = None, None", src)
    assert re.search(r"if cfg\.incoherence and not cfg\.diffusion and "
                     r"cfg\.task == \"gsm8k\":", src)
    assert "if judge_t5 is not None:" in src            # criterion appended
    assert '**({"t5_cut": t5_cut} if judge_t5 is not None else {})' in src
    # off: t5 is None -> t5_fired all False -> no label can be incoherence_abort
    assert "t5 = None" in src and "[False] * out.shape[0]" in src


def test_off_never_labels_incoherence_abort():
    """The termination chain: with t5_fired all False the pre-T5 labels are
    reproduced exactly (rep_abort > eos > budget_abort > eos)."""
    from mas.harness import generate
    src = inspect.getsource(generate.run_one)
    chain = re.search(r'elif fired\[k\]:\s+term = "rep_abort"\s+'
                      r'elif t5_fired\[k\]:\s+term = "incoherence_abort"\s+'
                      r't5_cut = t5\.cut\[k\]\s+elif hit_eos:', src)
    assert chain, "T5 must rank below T2 and above EOS in the label chain"


# ------------------------------------------------------------- (b) threshold
def test_first_cut_is_strict_and_first():
    assert first_cut([(128, 6.0), (160, 6.0000001), (192, 9)], 6.0) == 160
    assert first_cut([(128, 6.0), (160, 5.9)], 6.0) is None
    assert first_cut([], 6.0) is None
    assert first_cut([(128, 5.0), (160, 7.0), (192, 8.0)], 6.0) == 160
    assert first_cut([(128, 4.5)], 4.0) == 128           # tau is a parameter


def test_no_decision_before_a_full_window():
    n = WINDOW + MARGIN - 1
    fired, cut, _ = _drive([9.0] * n, n)
    assert fired is None and cut is None


def test_fires_exactly_at_the_first_window_above_tau_all_gibberish():
    n = 400
    fired, cut, _ = _drive([9.0] * n, n)
    assert cut == WINDOW                                 # first window
    # detection needs the window plus the MARGIN of unfinished-word tokens,
    # and happens on a CHECK_EVERY boundary
    assert fired >= WINDOW + MARGIN
    assert fired < WINDOW + MARGIN + IncoherenceCriteria.CHECK_EVERY + 1
    assert fired % IncoherenceCriteria.CHECK_EVERY == 0


@pytest.mark.parametrize("jump_at", [130, 170, 200, 260])
def test_fires_when_window_mean_first_exceeds_tau(jump_at):
    n = 520
    losses = _script(n, jump_at)                         # 3 nats then 9 nats
    cps = _replay_checkpoints(losses)
    expect = first_cut(cps, TAU)
    assert expect is not None
    # the window ending at `expect` is the first with mean > 6 ...
    assert all(m <= TAU for e, m in cps if e < expect)
    assert dict(cps)[expect] > TAU
    fired, cut, _ = _drive(losses, n)
    assert cut == expect                                 # ... and it fires there
    assert fired >= expect + MARGIN                      # never earlier
    assert fired <= expect + MARGIN + IncoherenceCriteria.CHECK_EVERY + STRIDE


def test_a_window_exactly_at_tau_does_not_fire():
    class J(ScriptedJudge):
        def checkpoints(self, c):
            return [(e, 6.0) for e in range(WINDOW, len(c) + 1, STRIDE)]
    fired, cut, _ = _drive([0.0] * 500, 500, judge=J([0.0] * 500))
    assert fired is None and cut is None
    fired, cut, _ = _drive([0.0] * 500, 500, tau=5.99, judge=J([0.0] * 500))
    assert cut == WINDOW


def test_coherent_answer_is_never_cut_and_tau_is_respected():
    n = 600
    fired, cut, _ = _drive([3.0] * n, n)
    assert fired is None
    fired, cut, _ = _drive([5.0] * n, n)                 # below 6: kept
    assert fired is None
    fired, cut, _ = _drive([5.0] * n, n, tau=4.0)        # same answer, tau 4
    assert cut == WINDOW


def test_a_finished_answer_is_never_cut():
    fired, cut, _ = _drive([9.0] * 400, 400, eos_at=5)
    assert fired is None and cut is None


def test_fired_row_stays_fired_and_cut_is_frozen():
    _, cut, crit = _drive([9.0] * 300, 300)
    assert cut == WINDOW
    x = torch.tensor([[7] * PLEN + _ids(400)])
    for _ in range(16):
        crit(x, None)
    assert crit.cut[0] == cut and bool(crit.fired[0])


def test_rows_are_independent():
    # row 0 gibberish, row 1 coherent: swap the judge losses per row
    lo, hi = ScriptedJudge([3.0] * 300), ScriptedJudge([9.0] * 300)
    class PerRow(ScriptedJudge):
        def __init__(self):
            super().__init__([0.0])
        def checkpoints(self, c):
            # row identity is carried by the first token (0 => gibberish)
            return (hi if c[0] == 3 else lo).checkpoints(c)
    crit = IncoherenceCriteria(PerRow(), None, PLEN, {49}, TAU, decode=_decode)
    a = _ids(300); b = _ids(300); a[0], b[0] = 0, 1
    for t in range(1, 301):
        x = torch.tensor([[7] * PLEN + a[:t], [7] * PLEN + b[:t]])
        crit(x, None)
    assert crit.fired.tolist() == [True, False]
    assert crit.cut[0] == WINDOW and crit.cut[1] is None


# --------------------------------------------- judge windows == replay windows
def test_judge_checkpoints_equal_replay_arithmetic():
    losses = [3 + 4 * math.sin(i / 7) ** 2 for i in range(333)]
    j = ScriptedJudge(losses)
    ids = list(range(333))
    got = j.checkpoints([i % 40 + 3 for i in ids])
    want = _replay_checkpoints(losses)
    assert [e for e, _ in got] == [e for e, _ in want]
    assert [e for e, _ in got] == list(range(WINDOW, 334, STRIDE))
    for (_, g), (_, w) in zip(got, want):
        assert g == pytest.approx(w, abs=1e-3)           # bf16-free fake LM
    assert j.checkpoints([1] * (WINDOW - 1)) == []


def test_replay_script_uses_the_same_constants_and_formula():
    path = os.path.join(MAS, "..", "paper", "scripts", "t5_replay.py")
    src = open(path, encoding="utf-8").read()
    assert re.search(r"WINDOW, STRIDE, MAX_TOK = 128, 32, 4096", src)
    assert "range(WINDOW, len(c) + 1, STRIDE)" in src
    assert "(cs[end] - cs[end - WINDOW]) / WINDOW" in src
    assert "if len(c) >= WINDOW" in src
    assert "[:MAX_TOK]" in src and "t not in drop" in src
    isrc = inspect.getsource(inc)
    assert "range(WINDOW, len(c) + 1, STRIDE)" in isrc
    assert "(cs[end] - cs[end - WINDOW]) / WINDOW" in isrc
    assert "[:MAX_TOK]" in isrc and "t not in self.drop" in isrc


@pytest.mark.parametrize("seed", range(6))
def test_online_cut_equals_offline_first_cut(seed):
    """(d) Random scripted answers: the online stop's cut point is the offline
    replay's first window above tau, or no cut on both sides."""
    g = torch.Generator().manual_seed(seed)
    n = int(torch.randint(140, 700, (1,), generator=g))
    base = float(torch.rand(1, generator=g)) * 4 + 2.5        # 2.5..6.5
    wob = torch.rand(n, generator=g) * 6
    losses = [float(base * 0.6 + w) for w in wob]
    losses = [max(l, 0.5) for l in losses]
    off = first_cut(_replay_checkpoints(losses), TAU)
    fired, cut, _ = _drive(losses, n)
    if off is None:
        assert cut is None and fired is None
    else:
        # the online stop can only see windows ending MARGIN before the end
        if off + MARGIN <= n:
            assert cut == off
        else:
            assert cut is None or cut == off


# ---------------------------------------- (c) label and scoring on abort (T2)
def test_label_is_incoherence_abort_and_ranks_below_t2():
    from mas.harness import generate
    src = inspect.getsource(generate.run_one)
    assert '"incoherence_abort"' in src
    assert src.index('term = "rep_abort"') < src.index('term = "incoherence_abort"') \
        < src.index('term = "eos"')


def test_scoring_on_abort_refuses_the_last_number_fallback():
    """generate.py scores `allow_fallback=(term == "eos")`: incoherence_abort,
    like rep_abort / budget_abort, gets no last-number fallback."""
    from mas.harness import generate
    from mas.harness.generate import extract_answer
    src = inspect.getsource(generate.run_one)
    assert 'allow_fallback=(term == "eos")' in src
    junk = "asdf qwer zxcv blah blah 5"        # gibberish ending on a number
    val_eos, m_eos, _ = extract_answer(junk, allow_fallback=True)
    val_abort, m_abort, _ = extract_answer(junk, allow_fallback=False)
    assert val_eos == "5" or val_eos == 5 or str(val_eos) == "5.0"
    assert val_abort is None                    # the lucky last number is refused
    # an explicit final answer in the partial text still counts (T2 rule)
    val_marked, _, _ = extract_answer("blah blah #### 42", allow_fallback=False)
    assert val_marked is not None and float(val_marked) == 42.0


# --------------------------------------------------------------- (e) metrics
def test_rate_is_in_the_metrics_and_none_when_off():
    from mas.harness import generate
    src = inspect.getsource(generate.run_one)
    assert '"incoherence_abort_rate": (terms.count("incoherence_abort") / max(n, 1)' in src
    assert "if judge_t5 is not None else None)" in src


def test_incoherence_abort_is_a_known_termination_downstream():
    root = os.path.join(MAS, "..", "paper", "scripts")
    hits = []
    for d in (os.path.join(MAS, "src"), os.path.join(MAS, "queue"), root):
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f.endswith(".py"):
                    s = open(os.path.join(dp, f), encoding="utf-8",
                             errors="ignore").read()
                    if "incoherence_abort" in s:
                        hits.append(os.path.relpath(os.path.join(dp, f), MAS))
    assert any(h.endswith("generate.py") for h in hits)
