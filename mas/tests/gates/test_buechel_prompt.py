"""
Gate G21 -- the Buechel et al. 2025 8-shot GSM8K protocol (external anchor).

  * the frozen protocol file is the hashed one, and its 8 shots are the
    GSM8K train items of their App. E.3;
  * buechel8 renders "<8 shots>Q: <question>\n\nA:" with no chat template,
    and stops on "Q:"/"Question:";
  * chat0 (the study prompt) is untouched and its run_ids are unchanged.
"""
from __future__ import annotations

import hashlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.harness import generate as G                          # noqa: E402
from mas.harness.runner import variant_tag                     # noqa: E402

FILE = os.path.abspath(os.path.join(HERE, "..", "..", "artifacts", "subsets",
                                    "buechel_gsm8k_8shot.json"))
SHA256 = "81e4c1dba2c059dcfbdec48684ccc6a47270fad2b81a9e47580198f9abd1af35"


class _NoTemplate:
    def apply_chat_template(self, *a, **k):
        raise AssertionError("buechel8 must not use a chat template")


def test_protocol_file_is_frozen():
    assert hashlib.sha256(open(FILE, "rb").read()).hexdigest() == SHA256
    d = G._buechel8()
    assert [s["train_index"] for s in d["shots"]] == \
        [6917, 3155, 6209, 7292, 3445, 331, 2121, 4188]
    assert all("<<" not in s["answer"] and "####" in s["answer"]
               for s in d["shots"])


def test_render_and_stops():
    p = G.build_prompt(_NoTemplate(), "How many?", prompt="buechel8")
    assert p.startswith("Q: The state of Virginia had 3.79 inches")
    assert p.endswith("#### 68\n\nQ: How many?\n\nA:")
    assert p.count("\n\nA: ") == 8 and p.count("Q: ") == 9
    assert G.stop_strings_for("buechel8") == ["Q:", "Question:"]
    assert G.stop_strings_for("chat0") == []


def test_chat0_unchanged_and_variant_distinct():
    assert variant_tag() == "" and variant_tag(prompt="chat0") == ""
    assert variant_tag(prompt="buechel8") != ""
    with pytest.raises(ValueError):
        G.build_prompt(_NoTemplate(), "q", prompt="nope")
