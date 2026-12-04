"""
Gate G30 -- the decoding budget is recorded, and never hashed.

Every registry start / done / failed record and every per-run metrics file
carries budget_tokens, thinking, max_new_tokens (the cap generate() actually
got) and prompt_style; done records and metrics also carry
generated_tokens_max.  None of these may enter the run_id or the variant
hash: existing run_ids are pinned here.
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MAS, "src"))

from mas.harness.runner import RunConfig, budget_record          # noqa: E402
from mas.harness.scoring import ANLI_MAX_TOKENS, IFEVAL_MAX_TOKENS  # noqa: E402
from mas.noise.primitives import Preset                          # noqa: E402

PRESETS = os.path.join(MAS, "configs", "presets")
FIELDS = {"budget_tokens", "thinking", "max_new_tokens", "prompt_style"}
# thinking is a variant field; the other recorded fields must not be.
UNHASHED = FIELDS - {"thinking"} | {"generated_tokens_max", "batch_size",
                                    "assistant_prefix"}


def _preset(name):
    return Preset.from_yaml(os.path.join(PRESETS, f"{name}.yaml"))


def _cfg(**kw):
    base = dict(model_id="m", model_short="qwen35_4b", preset=_preset("digital"),
                seed=0, age="fresh", cadence=None, layer="M")
    base.update(kw)
    return RunConfig(**base)


# ---------------------------------------------------------------- the record
def test_gsm8k_cap_is_the_budget():
    r = budget_record(_cfg(budget_tokens=995, thinking="off"))
    assert r == {"budget_tokens": 995, "thinking": "off",
                 "max_new_tokens": 995, "prompt_style": "chat0"}


def test_prefix_and_buechel_prompt_styles():
    assert budget_record(_cfg(assistant_prefix="<think>\n"))["prompt_style"] \
        == "chat0+prefix"
    assert budget_record(_cfg(prompt="buechel8"))["prompt_style"] == "buechel8"


def test_teacher_forced_tasks_decode_nothing():
    for task, style in (("arc", "lmeval_qa"), ("ppl", "raw_text"),
                        ("battery", "battery_raw"), ("gsm8k_tf", "chat0")):
        r = budget_record(_cfg(task=task, budget_tokens=777), "arc_c", rows=[
            {"noise_exposures": 1}])
        assert r["max_new_tokens"] is None and r["prompt_style"] == style
        assert r["generated_tokens_max"] is None
        assert r["budget_tokens"] == 777          # still recorded


def test_generating_secondary_tasks_use_their_own_caps():
    assert budget_record(_cfg(task="ifeval"))["max_new_tokens"] \
        == IFEVAL_MAX_TOKENS
    assert budget_record(_cfg(task="battery"), "anli_gen")["max_new_tokens"] \
        == ANLI_MAX_TOKENS


def test_diffusion_cap_is_gen_length():
    r = budget_record(_cfg(diffusion=True, budget_tokens=0, gen_length=512),
                      rows=[{"noise_exposures": 512}])
    assert r["max_new_tokens"] == 512 and r["generated_tokens_max"] == 512


def test_generated_max_is_the_longest_row():
    rows = [{"noise_exposures": n} for n in (12, 300, 41)]
    assert budget_record(_cfg(budget_tokens=512), rows=rows)[
        "generated_tokens_max"] == 300
    assert budget_record(_cfg(), rows=[])["generated_tokens_max"] is None


# ------------------------------------------------- never in run_id / variant
PINNED = [
    # (RunConfig overrides, run_id already in artifacts/registry.jsonl)
    (dict(model_short="qwen35_4b", preset="fefet_v2_read00125", age="1month",
          cadence=1024, layer="X5", thinking="off"),
     "MAS-X5-qwen35_4b-fefet_v2_read00125-a1mo-r1024-s0000-va8536635"),
    (dict(model_short="qwen35_4b", preset="digital", layer="M",
          task="battery", subset="battery_arc_c"),
     "MAS-M-qwen35_4b-digital-afresh-rnever-s0000-vaa918a11"),
    (dict(model_short="phi3_mini_b25", preset="hermes_pcm_buechel",
          layer="X0", prompt="buechel8", subset="gsm8k_full"),
     "MAS-X0-phi3_mini_b25-hermes_pcm_buechel-afresh-rnever-s0000-ve1ebdd12"),
    (dict(model_short="phi3_mini", preset="fefet_v2", age="1month",
          cadence=1024, layer="D3"),
     "MAS-D3-phi3_mini-fefet_v2-a1mo-r1024-s0000"),
]


@pytest.mark.parametrize("over,rid", PINNED)
@pytest.mark.parametrize("budget,bs,prefix", [(512, 8, ""), (8176, 16, ""),
                                              (995, 1, "<think>\n"),
                                              (0, 4, "")])
def test_run_id_ignores_budget(over, rid, budget, bs, prefix):
    over = dict(over)
    over["preset"] = _preset(over["preset"])
    cfg = _cfg(**over, budget_tokens=budget, batch_size=bs,
               assistant_prefix=prefix)
    assert cfg.run_id == rid
    assert not UNHASHED & set(cfg.variant)


# ---------------------------------------------------- end to end (CUDA only)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_run_one_writes_budget_everywhere(tmp_path):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    mid = "HuggingFaceTB/SmolLM2-360M-Instruct"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(mid)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.float32).cuda().eval()
    except Exception as e:                                      # noqa: BLE001
        pytest.skip(f"model not cached: {e}")
    from mas.harness.generate import run_one
    data = [{"qid": i, "question": f"What is {i} + 2?", "answer": str(i + 2)}
            for i in range(3)]
    cfg = RunConfig(model_id=mid, model_short="smollm2_360m",
                    preset=_preset("digital"), seed=0, layer="ZZ",
                    n_questions=3, batch_size=2, budget_tokens=7,
                    subset="g30", out_root=str(tmp_path), thinking="off")
    m = run_one(model, tok, cfg, data, verbose=False)
    reg = [json.loads(l) for l in open(tmp_path / "registry.jsonl")]
    assert [r["status"] for r in reg] == ["running", "done"]
    for rec in reg + [m, json.load(open(tmp_path / "metrics" /
                                        f"{cfg.run_id}.json"))]:
        assert rec["budget_tokens"] == 7 and rec["max_new_tokens"] == 7
        assert rec["thinking"] == "off" and rec["prompt_style"] == "chat0"
    assert 1 <= reg[1]["generated_tokens_max"] <= 7
    assert m["generated_tokens_max"] == reg[1]["generated_tokens_max"]
    assert cfg.run_id.startswith("MAS-ZZ-smollm2_360m-digital-afresh-rnever-s0000")
