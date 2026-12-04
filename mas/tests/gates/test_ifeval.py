"""
Gate G23 -- IFEval scoring (harness/scoring.py + vendored Google checker).

Known answer: Google's own GPT-4 responses (google-research @e6890f8,
fixture) scored by our adapter against the frozen 541-prompt set must give
the IFEval paper's GPT-4 figures to within 2 items (see PINNED).  The checker
picks random values for parameters an item does not specify, so scoring is
seeded.  Also pinned: the hashes of the frozen set and the vendored files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, SRC)
pytest.importorskip("langdetect")
pytest.importorskip("immutabledict")

from mas.harness.scoring import ifeval_check                   # noqa: E402

SET = os.path.join(HERE, "..", "..", "artifacts", "subsets", "ifeval_541.json")
SET_SHA = "956e2435b433c6486eea6612812a71009ef2a697441f01099c98c9ed3296b24e"
GPT4 = os.path.join(HERE, "..", "fixtures",
                    "ifeval_gpt4_responses_e6890f8.jsonl.gz")
VENDORED = {
    "instructions.py":
        "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py":
        "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py":
        "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "evaluation_lib.py":
        "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
}
PAPER = {"prompt_strict": 76.89, "inst_strict": 83.57,
         "prompt_loose": 79.30, "inst_loose": 85.37}


def _verdicts(seed=0):
    items = json.load(open(SET))
    resp = [json.loads(l) for l in gzip.open(GPT4, "rt")]
    assert len(resp) == len(items) == 541
    return [ifeval_check(it, r["response"], seed=seed)
            for it, r in zip(items, resp)]


def _totals(v):
    return {"prompt_strict": sum(all(c["strict"]) for c in v),
            "prompt_loose": sum(all(c["loose"]) for c in v),
            "inst_strict": sum(sum(c["strict"]) for c in v),
            "inst_loose": sum(sum(c["loose"]) for c in v),
            "n_inst": sum(len(c["strict"]) for c in v)}


def test_frozen_set_and_vendored_code_are_pinned():
    assert hashlib.sha256(open(SET, "rb").read()).hexdigest() == SET_SHA
    for f, h in VENDORED.items():
        p = os.path.join(SRC, "instruction_following_eval", f)
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == h, f


# Our seeded totals on the GPT-4 fixture (regression pin) and the paper's,
# in items: prompt strict 417 vs 416, loose 431 vs 429; instruction strict
# 698 vs 697, loose 714 vs 712 (of 834).  One item is the checker's own
# randomness (item 19); the rest is library versions (nltk, langdetect)
# against the paper's 2023 environment.  Agreement: <= 2 items, 0.37 pt.
PINNED = {"prompt_strict": 417, "prompt_loose": 431,
          "inst_strict": 698, "inst_loose": 714, "n_inst": 834}
PAPER_TOLERANCE_ITEMS = 2


def test_gpt4_known_answer():
    a = _totals(_verdicts(0))
    assert a == _totals(_verdicts(0)) == PINNED      # seeded + pinned
    for k, denom in (("prompt_strict", 541), ("prompt_loose", 541),
                     ("inst_strict", 834), ("inst_loose", 834)):
        paper_items = round(PAPER[k] * denom / 100)
        assert abs(a[k] - paper_items) <= PAPER_TOLERANCE_ITEMS, k


def test_only_unspecified_parameters_are_random():
    runs = [_verdicts(seed) for seed in range(6)]
    flaky = [i for i in range(541)
             if len({json.dumps(r[i]) for r in runs}) > 1]
    assert flaky == [19], flaky


def test_empty_response_follows_nothing():
    item = json.load(open(SET))[0]
    c = ifeval_check(item, "   ")
    assert not any(c["strict"]) and not any(c["loose"])
