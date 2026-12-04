#!/usr/bin/env python3
"""
run_mas.py -- drive the MAS study (manual §4).

    # Phase 2 clean baselines
    run_mas.py --models smollm2_360m --presets sram --seeds 0 --clean

    # Phase 3 Layer A survival matrix
    run_mas.py --models smollm2_360m baguettotron \
               --presets sram flash fefet reram pcm cmos discrete \
               --seeds 0..19

Every run is registry-idempotent: a run_id already marked done is skipped
(§3.1), so the study is resumable after any interruption.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
sys.path.insert(0, os.path.dirname(HERE))

from mas.harness.generate import run_one                      # noqa: E402
from mas.harness.linattn import pin_linear_attention         # noqa: E402
from mas.harness.runner import RunConfig, registry_has_done   # noqa: E402
from mas.noise.primitives import Preset                       # noqa: E402

PRESET_DIR = os.path.join(HERE, "configs", "presets")
ALL_PRESETS = ["sram", "flash", "fefet", "reram", "pcm", "cmos", "discrete"]

MODELS = {
    "smollm2_360m": dict(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        dtype="float32", batch_size=16, budget_tokens=512,
        assistant_prefix="",
    ),
    "baguettotron": dict(
        model_id="PleIAs/Baguettotron",
        dtype="float32", batch_size=16, budget_tokens=512,
        assistant_prefix="<think>\n",
    ),
    "qwen35_9b": dict(
        model_id="Qwen/Qwen3.5-9B",
        # Qwen3.5-9B is a thinking model: at 768 tokens only 12.5% of
        # smoke-test generations reached a natural EOS, so the budget was
        # truncating clean reasoning rather than bounding degeneration.
        # 2048 is a pre-freeze working value; B_m gets frozen from the
        # clean full-set baseline per AM-01 T4.
        dtype="bfloat16", batch_size=8, budget_tokens=2048,
        budget_tokens_nothink=512,
        assistant_prefix="",
        # 18 GB of weights: keeping the pristine copy alongside the
        # programmed one and the per-cell drift tensor does not fit in
        # 80 GB.  Drop the ideal after rho_W is taken, and reload the
        # model for each chip.
        drop_ideal=True,
    ),
    # The diffusion arm (manual §2.1).  Without it H7 -- "diffusion
    # decoder more weight-noise tolerant" -- has no data at all, and the
    # AR-vs-diffusion cost-per-answer comparison AM-01 asks for has only
    # one side.
    # --- Added 2026-09-23 (Nat Commun plan, section 2) -------------------
    # Qwen3.5 small series: a within-family scale axis up to the 9B above,
    # with a thinking on/off toggle on identical weights.  All four are
    # hybrid models (3 of every 4 layers are Gated DeltaNet linear
    # attention).  Budgets are PROVISIONAL: AM-01 T4 freezes B_m from each
    # model's clean run, T99 + 32, before any measurement cell.
    "qwen35_0p8b": dict(
        model_id="Qwen/Qwen3.5-0.8B",
        dtype="bfloat16", batch_size=32, budget_tokens=2048,
        budget_tokens_nothink=512, assistant_prefix="",
    ),
    "qwen35_2b": dict(
        model_id="Qwen/Qwen3.5-2B",
        dtype="bfloat16", batch_size=16, budget_tokens=2048,
        budget_tokens_nothink=512, assistant_prefix="",
        # One weight set (E9 streaming path, bit-identical by G16): the
        # non-streaming path keeps ~5 weight-sized tensors per layer and
        # OOMed at 36 GiB with the 248k-token LM head.
        drop_ideal=True,
    ),
    "qwen35_4b": dict(
        model_id="Qwen/Qwen3.5-4B",
        dtype="bfloat16", batch_size=16, budget_tokens=2048,
        budget_tokens_nothink=512, assistant_prefix="",
        # One weight set (E9 streaming path, bit-identical by G16): the
        # non-streaming path keeps ~5 weight-sized tensors per layer and
        # OOMed at 36 GiB with the 248k-token LM head.
        drop_ideal=True,
    ),
    # Pure full-attention control for the hybrid hypothesis, and the
    # autoregressive parent of Dream-7B (diffusion arm, same lineage).
    "qwen25_7b": dict(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        dtype="bfloat16", batch_size=8, budget_tokens=512,
        assistant_prefix="", drop_ideal=True,
    ),
    # Validation anchor only: Buechel et al. 2025 report off-the-shelf
    # Phi-3-mini GSM8K 79.91% -> 58.48% under their PCM hardware model.
    "phi3_mini": dict(
        model_id="microsoft/Phi-3-mini-4k-instruct",
        dtype="bfloat16", batch_size=16, budget_tokens=512,
        assistant_prefix="", drop_ideal=True,
    ),
    # External anchor ONLY (plan WP1.5, prereg v2 section 8): Buechel et al.
    # 2025 evaluated the pre-update Phi-3 revision (their App. E.2) in FP16
    # -- their noise code only keeps the weight dtype for float16 -- with
    # their 8-shot GSM8K protocol (--prompt buechel8), 512 new tokens.
    "phi3_mini_b25": dict(
        model_id="microsoft/Phi-3-mini-4k-instruct",
        revision="ff07dc01615f8113924aed013115ab2abd32115b",
        dtype="float16", batch_size=16, budget_tokens=512,
        assistant_prefix="", drop_ideal=True,
    ),
    # Diffusion arm, same lineage as its AR parent qwen25_7b (plan s. 2):
    # Dream-v0-Instruct-7B was initialised from Qwen2.5-7B.  Its own
    # diffusion_generate, greedy and deterministic (harness/dream_gen.py),
    # at LLaDA's exposure: 256 tokens in 128 denoising steps.
    "dream_7b": dict(
        model_id="Dream-org/Dream-v0-Instruct-7B",
        dtype="bfloat16", batch_size=8, assistant_prefix="",
        drop_ideal=True, trust_remote_code=True, auto_class="AutoModel",
        diffusion=True, diffusion_impl="dream",
        # Not a token budget (fixed steps, AM-01 s.1 exempts it), as LLaDA.
        budget_tokens=0,
        gen_length=256, diffusion_steps=128,
    ),
    # Dream under its AUTHORS' decoding protocol (README: temperature 0.2,
    # top-p 0.95, entropy order, 512 tokens / 512 steps), sampling seeded per
    # batch identically in every condition.  Greedy decoding is degenerate
    # for Dream (dream_7b above: 0.39, half the answers "The answer is N."
    # with no reasoning; probe 2026-09-25: greedy 0.35-0.43 vs this 0.80).
    # A documented deviation from the manual's greedy rule, for this model.
    "dream_7b_t02": dict(
        model_id="Dream-org/Dream-v0-Instruct-7B",
        dtype="bfloat16", batch_size=4, assistant_prefix="",
        drop_ideal=True, trust_remote_code=True, auto_class="AutoModel",
        diffusion=True, diffusion_impl="dream", budget_tokens=0,
        gen_length=512, diffusion_steps=512,
        dream_temperature=0.2, dream_top_p=0.95,
    ),
    "llada_8b": dict(
        model_id="GSAI-ML/LLaDA-8B-Instruct",
        dtype="bfloat16", batch_size=4,
        assistant_prefix="",
        drop_ideal=True,
        trust_remote_code=True,   # LLaDAModelLM ships in the repo
        # Not a token budget: LLaDA takes a FIXED number of denoising
        # steps, so cost per question is constant and AM-01 §1 exempts it
        # from T2-T4.  gen_length/steps are the diffusion equivalents, and
        # noise_exposures is counted in STEPS (Doc 2 §2.8).
        budget_tokens=0,
        diffusion=True,
        gen_length=256,
        diffusion_steps=128,
        block_length=32,
    ),
}


def _auto(spec):
    """The Auto class a model registers (Dream maps only AutoModel)."""
    import transformers
    return getattr(transformers, spec.get("auto_class",
                                          "AutoModelForCausalLM"))


def _adapt_remote_config(model) -> None:
    """
    Supply config defaults that transformers 4.x provided and 5.x does not.

    LLaDA's `modeling_llada.forward` reads `self.config.use_cache`
    unconditionally, but 5.x's PretrainedConfig no longer defines it, so
    the first forward pass dies with AttributeError.  LLaDAConfig.__init__
    declares `use_cache: bool = False`, so this restores the model's own
    default rather than inventing one -- and False is correct for
    masked-diffusion decoding, which re-reads the whole block each step
    and has no autoregressive KV cache to reuse.
    """
    # 4.x-era rotary tables are left uninitialised by 5.x loading
    # (llada_gen.restore_rope_buffers); recompute them before any use.
    from mas.harness.llada_gen import restore_rope_buffers
    n_rope = restore_rope_buffers(model)
    if n_rope:
        print(f"  [compat] recomputed {n_rope} rotary tables", flush=True)
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    for attr, default in (("use_cache", False),):
        try:
            getattr(cfg, attr)
        except AttributeError:
            setattr(cfg, attr, default)
            print(f"  [compat] config.{attr} = {default}", flush=True)


def parse_seeds(spec: list[str]) -> list[int]:
    out: list[int] = []
    for s in spec:
        if ".." in s:
            a, b = s.split("..")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return sorted(set(out))


def _t5_spec(tau: float) -> str:
    from mas.harness.incoherence import spec
    return spec(tau)


def _variant_kwargs(args) -> dict:
    """The RunConfig fields that are hashed into the run_id's variant tag."""
    return dict(periphery=args.periphery,
                digital_modules=args.digital_modules,
                rotate=args.rotate, thinking=args.thinking,
                calib_subset=args.calib_subset, read_seed=args.read_seed,
                lin_attn=args.lin_attn, rescale=args.rescale,
                prompt=args.prompt, task=args.task,
                incoherence=(_t5_spec(args.incoherence_abort)
                             if args.incoherence_abort is not None else ""))


def load_subset(name: str, n: int | None) -> list[dict]:
    path = os.path.join(HERE, "artifacts", "subsets", f"{name}.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):            # a single text (wikitext2_test)
        return [data]
    return data[:n] if n else data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODELS))
    ap.add_argument("--presets", nargs="+", default=ALL_PRESETS)
    ap.add_argument("--seeds", nargs="+", default=["0"])
    ap.add_argument("--subset", default="gsm8k_500_v1")
    ap.add_argument("--n", type=int, default=None,
                    help="truncate the subset (smoke tests only)")
    ap.add_argument("--layer", default="A")
    ap.add_argument("--age", default=None,
                    help="override the preset's default age")
    ap.add_argument("--cadence", default=None,
                    help="override the preset's default renorm cadence")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--diffusion_steps", type=int, default=None,
                    help="override LLaDA's denoising step count (P8). "
                         "The step count is NOT part of the run_id, so a "
                         "non-default value needs its own --layer to avoid "
                         "colliding with the 128-step runs in the registry.")
    ap.add_argument("--out_root", default=os.path.join(HERE, "artifacts"))
    ap.add_argument(
        "--adc_fs", choices=["dynamic", "frozen", "static", "static_tensor"],
        default="dynamic",
        help="ADC full-scale regime (LAB_RECORD E5).  'dynamic' is the "
             "historical oracle -- the reference is the running max of the "
             "output being digitised -- and is the default so earlier runs "
             "reproduce.  'frozen' implements Doc 2 2.4: a per-tile "
             "reference calibrated once from 32 probes, over-range clips.  "
             "'static' is aihwkit-lightning's operand bound with max|W| per "
             "output column (their per-channel clip); 'static_tensor' the "
             "same with max|W| per tensor (their default clip, N3).  "
             "NOT encoded in run_id, so a frozen run needs its own --layer.")
    ap.add_argument(
        "--adc_fs_pct", type=float, default=None,
        help="percentile for the frozen ADC reference (e.g. 99.9); "
             "default is the maximum.  Also not in the run_id.")
    # --- Variant settings (2026-09-23).  All hashed into the run_id, so
    # none of them needs its own --layer.
    ap.add_argument("--periphery", choices=["ideal", "realistic"],
                    default="ideal",
                    help="converter topology: 'ideal' = one ADC over the full "
                         "dot product (every run before 2026-09-23); "
                         "'realistic' = per-256-row-tile partial sums, "
                         "per-column ADC, digital accumulation")
    ap.add_argument("--digital_modules", default="",
                    help="comma-separated module classes kept digital: "
                         "head, attn_full, attn_linear, linear_gates, mlp")
    ap.add_argument("--rotate", choices=["none", "hadamard"], default="none")
    ap.add_argument("--rescale", default="none",
                    help="NORA rescaling baseline: none | smooth<lambda>, "
                         "e.g. smooth0.5 (Hou et al., DATE 2025)")
    ap.add_argument("--thinking", choices=["default", "on", "off"],
                    default="default",
                    help="hybrid reasoning templates (Qwen3.5): 'default' "
                         "passes nothing, which makes Qwen3.5 THINK")
    ap.add_argument("--calib_subset", default="",
                    help="subset for the frozen ADC calibration; default is "
                         "the historical first 32 items of --subset")
    ap.add_argument("--read_seed", type=int, default=0,
                    help="read-noise replicate on the same chip (E8); 0 = "
                         "the default stream")
    ap.add_argument("--lin_attn", choices=["torch", "fla"], default="torch",
                    help="linear-attention kernel for hybrid models "
                         "(Qwen3.5): 'torch' = the PyTorch reference used by "
                         "every earlier run; 'fla' = flash-linear-attention")
    ap.add_argument("--prompt", choices=["chat0", "buechel8"],
                    default="chat0",
                    help="prompt protocol: 'chat0' = the study's zero-shot "
                         "chat prompt; 'buechel8' = Buechel et al. 2025's "
                         "8-shot GSM8K protocol (external anchor only)")
    ap.add_argument("--task", choices=["gsm8k", "arc", "ppl", "ifeval", "gsm8k_tf", "battery"],
                    default="gsm8k",
                    help="metric: 'gsm8k' generation (primary); 'arc' "
                         "log-likelihood, 'ppl' perplexity, 'ifeval' "
                         "instruction following (secondary; pass the "
                         "matching --subset)")
    ap.add_argument("--tf_ref", default="",
                    help="task gsm8k_tf: results .jsonl of the clean cell "
                         "whose completions are teacher-forced")
    ap.add_argument("--floor_ref", default="",
                    help="results .jsonl of this model's clean confirmatory "
                         "cell: enables the prereg sec. 9 in-cell floor stop "
                         "(>= 150 reference items scored, <= 2 correct)")
    ap.add_argument("--incoherence_abort", type=float, default=None,
                    metavar="TAU",
                    help="T5 gibberish stop (prereg, LAB_RECORD E17): cut an "
                         "AR answer at the first 128-token window whose mean "
                         "SmolLM2-360M NLL exceeds TAU nats (study value 6); "
                         "hashed into the run_id")
    ap.add_argument("--resume", default="",
                    help="directory of saved <run_id>.partial.jsonl files: "
                         "continue each cell from its last full batch "
                         "(discovery cells only; recorded in the registry)")
    ap.add_argument("--budget_tokens", type=int, default=None,
                    help="override the model's token budget B_m")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    # Shared cards (LAB_RECORD E9): cap this process's GPU memory so a cell
    # that outgrows its estimate fails itself, never a neighbouring cell.
    if os.environ.get("MAS_MEM_CAP_GIB") and torch.cuda.is_available():
        _cap = float(os.environ["MAS_MEM_CAP_GIB"]) * 2**30
        _tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, _cap / _tot), 0)
        print(f"GPU memory cap: {_cap / 2**30:.0f} GiB", flush=True)

    # The run_id does not encode adc_fs, so a frozen run on the study
    # layer would overwrite the dynamic cell of the same
    # model/preset/age/cadence/seed and the registry would not show that
    # anything had happened.  This is the same schema hole that
    # diffusion_steps and subset fall through, and it has already cost
    # this study once; refuse it rather than document it.
    if (args.adc_fs in ("frozen", "static_tensor") and args.layer == "A"
            and args.periphery == "ideal"):
        ap.error(f"--adc_fs {args.adc_fs} needs its own --layer (e.g. --layer F): "
                 "adc_fs is not part of the run_id, so layer A would "
                 "silently overwrite the dynamic-FS cells.")

    # E20 item 4: the realistic periphery never applies the static bound,
    # so the run would silently use the frozen/dynamic reference.
    if args.adc_fs in ("static", "static_tensor") and args.periphery == "realistic":
        ap.error(f"--adc_fs {args.adc_fs} is not implemented for --periphery "
                 "realistic (it would silently run the frozen/dynamic "
                 "reference); use --periphery ideal or --adc_fs dynamic|frozen")

    seeds = parse_seeds(args.seeds)
    presets = {p: Preset.from_yaml(os.path.join(PRESET_DIR, f"{p}.yaml"))
               for p in args.presets}
    dataset = load_subset(args.subset, args.n)
    if args.task == "gsm8k_tf":
        # The known text: the clean cell's own completions, matched by qid.
        # Every item needs one; a partial reference is an error.
        if not args.tf_ref:
            ap.error("--task gsm8k_tf needs --tf_ref <clean results .jsonl>")
        ref = {}
        with open(args.tf_ref, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    ref[r["qid"]] = r
        miss = [it["qid"] for it in dataset if it["qid"] not in ref]
        if miss:
            ap.error(f"--tf_ref lacks {len(miss)} items (first {miss[:5]})")
        dataset = [dict(it, tf_ref=ref[it["qid"]]["completion_text"],
                        ref_correct=bool(ref[it["qid"]]["correct"]))
                   for it in dataset]

    # Plan first, so --dry_run shows the real work and the skip logic is
    # exercised before any weights are loaded.
    plan: list[tuple[str, str, int]] = []
    for model in args.models:
        for pname in args.presets:
            p = presets[pname]
            age = args.age or p.default_age
            cad = (None if args.cadence in (None, "never")
                   else int(args.cadence)) if args.cadence is not None \
                else p.default_cadence
            for seed in seeds:
                cfg = RunConfig(
                    model_id=MODELS[model]["model_id"], model_short=model,
                    preset=p, seed=seed, age=age, cadence=cad,
                    layer=args.layer, n_questions=len(dataset),
                    subset=args.subset, out_root=args.out_root,
                    adc_fs=args.adc_fs, adc_fs_pct=args.adc_fs_pct,
                    **_variant_kwargs(args),
                )
                if registry_has_done(args.out_root, cfg.run_id):
                    print(f"  skip (done) {cfg.run_id}")
                    continue
                plan.append((model, pname, seed))

    print(f"\n{len(plan)} runs pending "
          f"({len(args.models)} models x {len(args.presets)} presets "
          f"x {len(seeds)} chips), {len(dataset)} questions each")
    if args.dry_run:
        for m, p, s in plan:
            print(f"  {m:<14} {p:<9} chip {s}")
        v = _variant_kwargs(args)
        from mas.harness.runner import variant_fields, variant_tag
        vt = variant_tag(adc_fs=args.adc_fs, adc_fs_pct=args.adc_fs_pct,
                         subset=args.subset, **v)
        print(f"  variant: {variant_fields(adc_fs=args.adc_fs, adc_fs_pct=args.adc_fs_pct, subset=args.subset, **v) or 'none'}"
              f"  tag: {vt or '(legacy run_id)'}")
        return 0
    if not plan:
        print("Nothing to do.")
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16,
              "float16": torch.float16}

    # One model load serves every preset/chip for that model -- the
    # idempotency rule's "never reload weights unnecessarily" (§3.1).
    for model_name in args.models:
        todo = [(p, s) for m, p, s in plan if m == model_name]
        if not todo:
            continue
        spec = MODELS[model_name]
        print(f"\n=== loading {spec['model_id']} ===", flush=True)
        trc = spec.get("trust_remote_code", False)
        # Pinned Hub revision (None = whatever is cached as main).
        rev = spec.get("revision")
        if trc:
            # LLaDA's bundled modelling code predates transformers 5.x;
            # see llada_gen.patch_for_transformers_v5.
            from mas.harness.llada_gen import patch_for_transformers_v5
            patch_for_transformers_v5()
        tok = AutoTokenizer.from_pretrained(spec["model_id"],
                                            trust_remote_code=trc,
                                            revision=rev)
        # Baguettotron's tokenizer exposes NEITHER a pad token nor an eos
        # token (both None), while its config carries eos_token_id = 2 =
        # <|end_of_text|>.  Trusting the tokenizer alone would leave the
        # model with no stop token, so every generation would run to the
        # full budget and every completion would look like a runaway --
        # exactly the failure mode the study is trying to measure, injected
        # by the harness.  The config is the authority.
        from transformers import AutoConfig
        cfg_eos = getattr(AutoConfig.from_pretrained(
            spec["model_id"], trust_remote_code=trc, revision=rev),
                          "eos_token_id", None)
        if tok.eos_token_id is None and cfg_eos is not None:
            eid = cfg_eos[0] if isinstance(cfg_eos, (list, tuple)) else cfg_eos
            tok.eos_token = tok.convert_ids_to_tokens(int(eid))
        if tok.pad_token_id is None:
            if tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token
            else:
                tok.add_special_tokens({"pad_token": "[PAD]"})
        print(f"  eos={tok.eos_token!r}/{tok.eos_token_id}  "
              f"pad={tok.pad_token!r}/{tok.pad_token_id}", flush=True)
        # For drop_ideal models the per-cell loop loads its own copy, so
        # loading here too would just double the peak.
        model = None if spec.get("drop_ideal") else \
            _auto(spec).from_pretrained(
                spec["model_id"], dtype=dtypes[spec["dtype"]],
                trust_remote_code=trc, revision=rev).cuda().eval()
        if model is not None:
            _adapt_remote_config(model)
            pin_linear_attention(model, args.lin_attn)

        for pname, seed in todo:
            p = presets[pname]
            age = args.age or p.default_age
            cad = (None if args.cadence in (None, "never")
                   else int(args.cadence)) if args.cadence is not None \
                else p.default_cadence
            cfg = RunConfig(
                model_id=spec["model_id"], model_short=model_name,
                preset=p, seed=seed, age=age, cadence=cad,
                layer=args.layer, n_questions=len(dataset),
                batch_size=args.batch_size or spec["batch_size"],
                budget_tokens=(args.budget_tokens
                               or (spec.get("budget_tokens_nothink")
                                   if args.thinking == "off" else None)
                               or spec["budget_tokens"]),
                assistant_prefix=spec["assistant_prefix"],
                subset=args.subset, out_root=args.out_root,
                drop_ideal=spec.get("drop_ideal", False),
                diffusion=spec.get("diffusion", False),
                diffusion_impl=spec.get("diffusion_impl", "llada"),
                dream_temperature=spec.get("dream_temperature", 0.0),
                dream_top_p=spec.get("dream_top_p"),
                resume_dir=args.resume,
                floor_ref=args.floor_ref,
                tf_ref=args.tf_ref,
                gen_length=spec.get("gen_length", 256),
                diffusion_steps=(args.diffusion_steps
                                 or spec.get("diffusion_steps", 128)),
                block_length=spec.get("block_length", 32),
                adc_fs=args.adc_fs,
                adc_fs_pct=args.adc_fs_pct,
                **_variant_kwargs(args),
            )
            try:
                if cfg.drop_ideal and model is None:
                    # The previous cell released this model's pristine
                    # weights, so it cannot be re-programmed; reload.
                    model = _auto(spec).from_pretrained(
                        spec["model_id"],
                        dtype=dtypes[spec["dtype"]],
                        trust_remote_code=trc, revision=rev).cuda().eval()
                    _adapt_remote_config(model)
                    pin_linear_attention(model, args.lin_attn)
                run_one(model, tok, cfg, dataset)
                if cfg.drop_ideal:
                    del model
                    model = None
                    torch.cuda.empty_cache()
            except Exception as e:            # noqa: BLE001
                import traceback
                traceback.print_exc()
                from mas.harness.runner import budget_record, registry_append
                registry_append(args.out_root, {
                    "run_id": cfg.run_id, "status": "failed",
                    "error": str(e), "finished": time.time(),
                    **budget_record(cfg, dataset[0].get("task")
                                    if args.task == "battery" else None),
                })
                if cfg.drop_ideal:
                    # A failed cell may have consumed the weights (E9);
                    # never hand them to the next cell -- reload instead.
                    model = None
                    torch.cuda.empty_cache()
        if model is not None:
            del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
