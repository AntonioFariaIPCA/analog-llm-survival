"""
Gate G27 -- the in-cell floor stop.

Reference set = items the model's clean confirmatory cell answered
correctly.  No decision before 150 reference items are scored; then one
decision: stop iff at most 2 of them are correct.  Items outside the
reference set never count.  A missing or empty reference is an error.
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from mas.harness.generate import floor_check, floor_reference  # noqa: E402


def _rows(qids, correct):
    return [{"qid": q, "correct": c} for q, c in zip(qids, correct)]


def test_no_decision_before_150_reference_items():
    ref = set(range(0, 400, 2))                   # even qids
    rows = _rows(range(298), [False] * 298)       # 149 reference items
    assert floor_check(rows, ref) is None


def test_stops_at_k_le_2():
    ref = set(range(0, 400, 2))
    c = [False] * 300
    c[0] = c[2] = True                            # 2 reference hits
    d = floor_check(_rows(range(300), c), ref)
    assert d["stopped"] and d["n"] == 150 and d["k"] == 2
    assert d["items_scored"] == 300


def test_runs_on_at_k_3():
    ref = set(range(0, 400, 2))
    c = [False] * 300
    c[0] = c[2] = c[4] = True
    d = floor_check(_rows(range(300), c), ref)
    assert not d["stopped"] and d["k"] == 3


def test_non_reference_items_never_count():
    ref = set(range(0, 400, 2))
    c = [q % 2 == 1 for q in range(300)]          # all odd (non-ref) correct
    d = floor_check(_rows(range(300), c), ref)
    assert d["stopped"] and d["k"] == 0


def test_reference_file(tmp_path):
    p = tmp_path / "clean.jsonl"
    p.write_text("\n".join(json.dumps({"qid": q, "correct": q % 3 == 0})
                           for q in range(30)) + "\n")
    assert floor_reference(str(p)) == {q for q in range(30) if q % 3 == 0}
    with pytest.raises(FileNotFoundError):
        floor_reference(str(tmp_path / "missing.jsonl"))
    e = tmp_path / "none.jsonl"
    e.write_text(json.dumps({"qid": 1, "correct": False}) + "\n")
    with pytest.raises(ValueError):
        floor_reference(str(e))


def test_break_sits_in_the_batch_loop():
    """Static: the stop must leave the batch loop (not an inner loop) and
    come after the batch's rows are written to the live file."""
    src = open(os.path.join(HERE, "..", "..", "src", "mas", "harness",
                            "generate.py")).read()
    i_flush = src.index("live.flush()\n            if floor_ref is not None")
    i_break = src.index("break", i_flush)
    line = src[src.rfind("\n", 0, i_break) + 1:i_break]
    assert line == " " * 20, repr(line)           # inside `if stopped:` of the bi-loop
