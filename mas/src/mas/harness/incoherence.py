"""
incoherence.py -- T5, the online gibberish stop (prereg; LAB_RECORD E17, N7e).

The rule, fixed from the window replay on 43 000 saved answers (E17): a
small fixed judge LM (SmolLM2-360M-Instruct) reads the answer so far after
the neutral prefix "Text:\\n", with the generating model's special tokens
stripped as strings and the judge's own special ids dropped (metric v2,
paper/scripts/judge_ppl.py).  Once the answer has WINDOW judge tokens, every
STRIDE judge tokens the mean judge NLL of the last WINDOW tokens is compared
with tau; the answer is cut at the first window above it.  tau = 6 nats cut
no answer in a working discovery cell and saved 26 % of generated tokens.

Like T2 this is a pure observer: it never changes a token the model emits,
it only stops asking for more.  An aborted answer is scored like a T2 abort
(extraction cascade without the last-number fallback), so gibberish can
never score by a lucky last number.  An answer that has already ended
(EOS) is never cut.

One implementation, two callers: `JudgeT5.checkpoints` is what the offline
replay (paper/scripts/t5_replay.py) computes, and `IncoherenceCriteria`
calls the same function on the growing prefix, so gate G28 can check that
the online stop reproduces the replay's cut points.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from transformers import StoppingCriteria

JUDGE_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
PREFIX = "Text:\n"
WINDOW, STRIDE, MAX_TOK = 128, 32, 4096
TAU = 6.0
# Judge tokens held back at the end of a growing prefix: the last word may
# still be incomplete, so its judge tokenisation is not final yet.  Only
# delays the stop by a few tokens; never moves the cut point.
MARGIN = 8


def spec(tau: float = TAU) -> str:
    """Canonical description hashed into the run_id (variant field)."""
    return f"t5:{JUDGE_ID}:w{WINDOW}:s{STRIDE}:tau{tau:g}"


def first_cut(checkpoints, tau: float = TAU) -> Optional[int]:
    """End (judge tokens) of the first window whose mean NLL exceeds tau."""
    for end, m in checkpoints:
        if m > tau:
            return end
    return None


class JudgeT5:
    """The fixed judge: text -> judge ids -> window-mean NLL checkpoints."""

    def __init__(self, gen_model_id: str, device, judge_id: str = JUDGE_ID):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(judge_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            judge_id, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.drop = set(self.tok.all_special_ids)
        try:
            gt = AutoTokenizer.from_pretrained(gen_model_id, trust_remote_code=True)
            self.gen_special = sorted(set(gt.all_special_tokens) - {""},
                                      key=len, reverse=True)
        except Exception:                      # noqa: BLE001  (as the replay)
            self.gen_special = []
        self.pre = self.tok(PREFIX, add_special_tokens=False)["input_ids"]

    def ids(self, text: str) -> list[int]:
        for sp in self.gen_special:
            text = text.replace(sp, "")
        return [t for t in self.tok(text, add_special_tokens=False)["input_ids"]
                if t not in self.drop][:MAX_TOK]

    @torch.no_grad()
    def checkpoints(self, c: list[int]) -> list[tuple[int, float]]:
        """(end, mean NLL of tokens end-WINDOW..end-1) for end = WINDOW,
        WINDOW+STRIDE, ... <= len(c)."""
        if len(c) < WINDOW:
            return []
        p = self.pre
        ids = torch.tensor([p + c], device=self.device)
        lg = self.model(input_ids=ids).logits[0, len(p) - 1:len(p) - 1 + len(c)]
        loss = F.cross_entropy(lg.float(), ids[0, len(p):], reduction="none")
        cs = torch.cat([loss.new_zeros(1), loss.cumsum(0)])
        return [(end, float((cs[end] - cs[end - WINDOW]) / WINDOW))
                for end in range(WINDOW, len(c) + 1, STRIDE)]


class IncoherenceCriteria(StoppingCriteria):
    """T5 as a stopping criterion.  `fired[k]` marks rows cut; `cut[k]` is
    the judge-token end of the window that fired (recorded per answer)."""

    CHECK_EVERY = 8

    def __init__(self, judge: JudgeT5, gen_tokenizer, prompt_len: int,
                 pad_ids: set, tau: float = TAU, decode=None):
        self.judge, self.gtok, self.prompt_len = judge, gen_tokenizer, prompt_len
        self.pad_ids = set(pad_ids)
        self.tau = tau
        self.decode = decode
        self.fired: Optional[torch.Tensor] = None
        self.cut: list = []
        self._next: list = []
        self._steps = 0
        # Host copy of `fired` and the pad ids on the device (E22): the
        # per-row checks below used to read `fired[k]` and build the pad
        # tensor per row, one device synchronisation each.
        self._fired_host: list = []
        self._pad_t: Optional[torch.Tensor] = None

    def _saturated(self, k: int) -> bool:
        """True when row k can never be checked again (E22).  The judge's
        ids() truncates at MAX_TOK, so avail = len(c) - MARGIN never exceeds
        MAX_TOK - MARGIN; once the next window ends beyond that, check_row
        returns at its first test whatever the text is.  Skipping it skips
        a full decode and judge tokenisation of the row (every CHECK_EVERY
        steps, for every runaway row) and changes no decision.  Only for the
        study's judge, whose ids() is the truncating one."""
        return (self._next[k] > MAX_TOK - MARGIN
                and type(self.judge).ids is JudgeT5.ids)

    def check_row(self, k: int, row: torch.Tensor) -> None:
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
            self._fired_host[k] = True
            self.cut[k] = end
        else:
            self._next[k] = cps[-1][0] + STRIDE

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs):
        n = input_ids.shape[0]
        if self.fired is None:
            self.fired = torch.zeros(n, dtype=torch.bool, device=input_ids.device)
            self.cut, self._next = [None] * n, [WINDOW] * n
            self._fired_host = [False] * n
        self._steps += 1
        if self._steps % self.CHECK_EVERY:
            return self.fired
        live = [k for k in range(n)
                if not self._fired_host[k] and not self._saturated(k)]
        if not live:
            return self.fired
        gen = input_ids[:, self.prompt_len:]
        # A finished row (EOS emitted, then padding) is never cut.  One
        # batched test (one synchronisation) instead of one per row; the
        # same booleans.
        if self.pad_ids:
            if self._pad_t is None or self._pad_t.device != gen.device:
                self._pad_t = torch.tensor(sorted(self.pad_ids),
                                           device=gen.device)
            finished = torch.isin(gen, self._pad_t).any(dim=1).tolist()
        else:
            finished = [False] * n
        for k in live:
            if finished[k]:
                continue
            self.check_row(k, gen[k])
        return self.fired
