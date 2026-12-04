"""
Gate G25 -- safe_decode: ids with no token string (padded output rows beyond
the vocabulary, emitted only by a heavily noisy model) are dropped and
counted instead of crashing the cell; valid ids decode unchanged.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

transformers = pytest.importorskip("transformers")
from mas.harness.generate import safe_decode                     # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"   # vocab padded like Dream's


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL)
    except Exception as e:                                      # noqa: BLE001
        pytest.skip(f"tokenizer not cached: {e}")


def test_valid_ids_decode_exactly(tok):
    ids = tok("The answer is 42.<|im_end|>", add_special_tokens=False).input_ids
    assert safe_decode(tok, ids) == (tok.decode(ids, skip_special_tokens=False), 0)


def test_padded_rows_are_dropped_and_counted(tok):
    ids = tok("The answer is 42.", add_special_tokens=False).input_ids
    bad = [152000, 152063]                      # past the real vocabulary
    assert tok.convert_ids_to_tokens(bad) == [None, None]
    text, n = safe_decode(tok, ids[:2] + bad + ids[2:])
    assert n == 2 and text == tok.decode(ids, skip_special_tokens=False)


def test_dream_tokenizer_no_longer_crashes():
    try:
        t = transformers.AutoTokenizer.from_pretrained(
            "Dream-org/Dream-v0-Instruct-7B", trust_remote_code=True)
    except Exception as e:                                      # noqa: BLE001
        pytest.skip(f"Dream tokenizer not cached: {e}")
    ids = t("The answer is 7.", add_special_tokens=False).input_ids
    with pytest.raises(TypeError):
        t.decode(ids + [152000], skip_special_tokens=False)    # plain decode raises
    text, n = safe_decode(t, ids + [152000])
    assert n == 1 and text == t.decode(ids, skip_special_tokens=False)
