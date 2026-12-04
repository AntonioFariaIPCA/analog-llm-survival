"""
scoring.py -- secondary metrics (pre-registration v2, s. 3): arc, ppl, ifeval,
gsm8k_tf.

All run through the model exactly as it stands inside run_one -- programmed,
aged, ADC-calibrated -- so they measure the same analog chip as generation,
only without free decoding:

  arc  ARC-Challenge, 0-shot log-likelihood in lm-eval's format
       ("Question: {q}\\nAnswer:" + " {choice}", no chat template).  The
       continuation is encoded separately and appended to the context, as
       lm-eval does.  Rows carry both `acc` (argmax of the summed log-prob)
       and `acc_norm` (divided by the continuation's length in bytes, the
       headline ARC-Challenge figure); `correct` is acc_norm.
  ppl  WikiText-2 test perplexity: the joined test text tokenised once,
       cut into non-overlapping windows of PPL_WINDOW tokens (the last,
       shorter one kept); every predicted token counts once.  One window is
       one bootstrap item.

  ifeval  IFEval (Google's full 541 prompts): the prompt as the only user
       turn of the chat template (no system prompt), greedy, up to
       IFEVAL_MAX_TOKENS new tokens; any thinking block is removed; scored
       by Google's vendored checker (strict and loose), seeded so the
       verdict is deterministic.  `correct` is prompt-level strict.

  gsm8k_tf  the model's own clean GSM8K answers, teacher-forced (owner's
       proposal 2026-09-26: score the chip on output we already know).
       Each item is the generation prompt (build_prompt, left-padded,
       position ids from the mask as generate() uses them) followed by the
       clean cell's completion, cut after its first EOS.  Per item: the
       number of reference tokens, the summed NLL, how many the chip ranks
       first, the first position where it does not (`first_div`), and whether
       it ranks EOS first where the clean answer ended.  The headline is
       the token agreement rate relative to the CLEAN model scored the same
       way (not 1.0: in bf16 near-tied tokens flip between batch
       compositions and between cached decoding and a full forward -- the
       clean Qwen2.5-7B agrees with its own saved answers on 97.2 % of
       tokens, and regenerating item 1 alone already differs at token 1;
       LAB_RECORD E15).  `first_div` is therefore descriptive, never an
       exact divergence point, and `correct` (no disagreement at all) is
       not a headline figure.

Diffusion decoders are refused: a masked-diffusion model has no
left-to-right likelihood, and its Monte-Carlo ELBO is a different quantity.

Rows are right-padded; the analog periphery quantises per token row (DAC per
vector, ADC per output row), so padding cannot leak into real positions.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

PPL_WINDOW = 1024


def _cont_logprob(model, seqs: list[list[int]], cont_lens: list[int],
                  pad_id: int) -> list[float]:
    """Sum of log p(continuation tokens) for each right-padded sequence."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    dev = next(model.parameters()).device
    with torch.no_grad():
        logits = model(input_ids=ids.to(dev),
                       attention_mask=att.to(dev)).logits
    out = []
    for i, (s, n) in enumerate(zip(seqs, cont_lens)):
        # logits at t predict token t+1: continuation = last n tokens of s.
        pred = logits[i, len(s) - 1 - n:len(s) - 1].float()
        tgt = ids[i, len(s) - n:len(s)].to(dev)
        out.append(float(F.log_softmax(pred, -1)
                         .gather(-1, tgt[:, None]).sum()))
    return out


def score_arc(model, tokenizer, items: list[dict], batch_size: int = 16,
              progress=None, **_) -> list[dict]:
    pad = tokenizer.pad_token_id
    pairs = []                               # (item index, choice index)
    seqs, cont_lens, byte_lens = [], [], []
    for ii, it in enumerate(items):
        ctx = tokenizer(f"Question: {it['question']}\nAnswer:").input_ids
        for ci, ch in enumerate(it["choices"]):
            cont = tokenizer(" " + ch, add_special_tokens=False).input_ids
            pairs.append((ii, ci))
            seqs.append(ctx + cont)
            cont_lens.append(len(cont))
            byte_lens.append(len((" " + ch).encode("utf-8")))
    lp = []
    for i in range(0, len(seqs), batch_size):
        lp += _cont_logprob(model, seqs[i:i + batch_size],
                            cont_lens[i:i + batch_size], pad)
        if progress:
            progress(min(i + batch_size, len(seqs)), len(seqs))
    per = [[] for _ in items]
    for (ii, ci), l, b in zip(pairs, lp, byte_lens):
        per[ii].append((l, l / b))
    rows = []
    for it, sc in zip(items, per):
        raw = max(range(len(sc)), key=lambda c: sc[c][0])
        norm = max(range(len(sc)), key=lambda c: sc[c][1])
        gold = it["labels"].index(it["answer"])
        rows.append({"qid": it["qid"], "gold": it["answer"],
                     "pred": it["labels"][norm],
                     "correct": norm == gold, "acc": raw == gold,
                     "loglik": [s[0] for s in sc],
                     "termination": "n/a", "n_tokens": 0,
                     "format_valid": True, "noise_exposures": 0})
    return rows


def score_ppl(model, tokenizer, text: str, batch_size: int = 4,
              window: int = PPL_WINDOW, progress=None, **_) -> list[dict]:
    ids = tokenizer(text, add_special_tokens=False,
                    return_tensors="pt").input_ids[0]
    wins = [ids[i:i + window] for i in range(0, len(ids), window)]
    wins = [w for w in wins if len(w) >= 2]
    dev = next(model.parameters()).device
    rows = []
    for i in range(0, len(wins), batch_size):
        chunk = wins[i:i + batch_size]
        L = max(len(w) for w in chunk)
        x = torch.full((len(chunk), L), tokenizer.pad_token_id,
                       dtype=torch.long)
        att = torch.zeros_like(x)
        for j, w in enumerate(chunk):
            x[j, :len(w)] = w
            att[j, :len(w)] = 1
        with torch.no_grad():
            logits = model(input_ids=x.to(dev),
                           attention_mask=att.to(dev)).logits
        for j, w in enumerate(chunk):
            n = len(w) - 1
            nll = F.cross_entropy(logits[j, :n].float(), w[1:].to(dev),
                                  reduction="sum")
            rows.append({"qid": i + j, "nll_sum": float(nll),
                         "n_pred": n, "correct": None,
                         "termination": "n/a", "n_tokens": len(w),
                         "format_valid": True, "noise_exposures": 0})
        del logits
        if progress:
            progress(min(i + batch_size, len(wins)), len(wins))
    return rows


IFEVAL_MAX_TOKENS = 1280          # lm-eval's IFEval generation budget


def _ifeval_prompt(tokenizer, prompt: str, thinking: str) -> str:
    """The benchmark prompt as the only user turn: no system prompt (the
    study's GSM8K instruction must not leak into IFEval)."""
    kw = {} if thinking == "default" else {"enable_thinking": thinking == "on"}
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, **kw)
    except Exception:
        return prompt


def ifeval_check(item: dict, response: str, seed: int = 0) -> dict:
    """
    Google's strict and loose checks (vendored instruction_following_eval,
    unmodified), made deterministic: the checker draws random parameters
    for any it is not given, and langdetect is random unless seeded, so
    both are seeded before every item.  Unseeded, two GPT-4 items flip
    between runs (gate G23).
    """
    import random

    from instruction_following_eval import evaluation_lib as E
    from langdetect import DetectorFactory

    inp = E.InputExample(key=item["qid"],
                         instruction_id_list=item["instruction_id_list"],
                         prompt=item["prompt"], kwargs=item["kwargs"])
    out = {}
    for mode, fn in (("strict", E.test_instruction_following_strict),
                     ("loose", E.test_instruction_following_loose)):
        random.seed(seed)
        DetectorFactory.seed = seed
        o = fn(inp, {item["prompt"]: response})
        out[mode] = list(o.follow_instruction_list)
    return out


def score_ifeval(model, tokenizer, items: list[dict], batch_size: int = 16,
                 progress=None, cfg=None, eos_ids=None, **_) -> list[dict]:
    thinking = getattr(cfg, "thinking", "default")
    end_think = tokenizer.convert_tokens_to_ids("</think>")
    if not isinstance(end_think, int) or end_think == tokenizer.unk_token_id:
        end_think = None
    dev = next(model.parameters()).device
    rows = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        texts = [_ifeval_prompt(tokenizer, it["prompt"], thinking)
                 for it in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        padding_side="left", add_special_tokens=False
                        ).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=IFEVAL_MAX_TOKENS,
                                 do_sample=False,
                                 eos_token_id=eos_ids or None,
                                 pad_token_id=tokenizer.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for it, gen in zip(chunk, out[:, plen:].tolist()):
            stop = next((k for k, t in enumerate(gen) if t in (eos_ids or [])),
                        None)
            body = gen[:stop] if stop is not None else gen
            if end_think is not None and end_think in body:
                body = body[len(body) - body[::-1].index(end_think):]
            resp = tokenizer.decode(body, skip_special_tokens=True).strip()
            chk = ifeval_check(it, resp)
            rows.append({"qid": it["qid"], "response": resp,
                         "correct": all(chk["strict"]),
                         "inst_strict": chk["strict"],
                         "correct_loose": all(chk["loose"]),
                         "inst_loose": chk["loose"],
                         "termination": ("eos" if stop is not None
                                         else "budget_abort"),
                         "n_tokens": len(gen if stop is None else gen[:stop]),
                         "format_valid": True,
                         "noise_exposures": len(gen)})
        if progress:
            progress(min(i + batch_size, len(items)), len(items))
    return rows


def _ref_ids(tokenizer, text: str, eos_ids) -> tuple[list[int], bool]:
    """Token ids of a saved completion, cut after its first EOS (the
    padding generate() appends after a finished row is dropped)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    for k, t in enumerate(ids):
        if t in (eos_ids or []):
            return ids[:k + 1], True
    return ids, False


def score_gsm8k_tf(model, tokenizer, items: list[dict], batch_size: int = 4,
                   progress=None, cfg=None, eos_ids=None, **_) -> list[dict]:
    from mas.harness.generate import build_prompt
    import inspect
    takes_pos = "position_ids" in inspect.signature(model.forward).parameters
    dev = next(model.parameters()).device
    pad = tokenizer.pad_token_id
    rows = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        seqs, refs = [], []
        for it in chunk:
            p = tokenizer(build_prompt(tokenizer, it["question"],
                                       cfg.assistant_prefix, cfg.thinking,
                                       cfg.prompt))["input_ids"]
            r, has_eos = _ref_ids(tokenizer, it["tf_ref"], eos_ids)
            seqs.append(p + r)
            refs.append((r, has_eos))
        L = max(len(x) for x in seqs)
        K = max(len(r) for r, _ in refs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, x in enumerate(seqs):                 # left padding
            ids[j, L - len(x):] = torch.tensor(x)
            att[j, L - len(x):] = 1
        ids, att = ids.to(dev), att.to(dev)
        kw = dict(input_ids=ids, attention_mask=att, logits_to_keep=K + 1)
        if takes_pos:
            kw["position_ids"] = (att.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            logits = model(**kw).logits              # (B, K+1, V)
        for j, (it, (r, has_eos)) in enumerate(zip(chunk, refs)):
            n = len(r)
            # logits[:, t] predicts position L-K-1+t+1; the reference
            # occupies the last n positions of the row.
            pred = logits[j, K - n:K]
            tgt = torch.tensor(r, device=dev)
            nll = agree = 0.0
            hits = []
            for a in range(0, n, 512):               # bounded fp32 memory
                lp = F.log_softmax(pred[a:a + 512].float(), -1)
                t = tgt[a:a + 512]
                nll -= float(lp.gather(-1, t[:, None]).sum())
                h = (lp.argmax(-1) == t)
                hits.append(h)
            h = torch.cat(hits) if hits else torch.zeros(0, dtype=torch.bool)
            agree = int(h.sum())
            miss = (~h).nonzero()
            first = int(miss[0]) if len(miss) else n
            rows.append({"qid": it["qid"], "n_ref": n, "nll_sum": nll,
                         "agree": agree, "first_div": first,
                         "ref_eos": has_eos,
                         "end_ok": bool(has_eos and n and h[-1]),
                         "ref_correct": bool(it.get("ref_correct")),
                         "correct": first == n,
                         "termination": "eos", "n_tokens": n,
                         "format_valid": True, "noise_exposures": n})
        if progress:
            progress(min(i + batch_size, len(items)), len(items))
    return rows


ANLI_VERDICTS = [("No it is a contradiction", 2), ("No it is neutral", 1),
                 ("Yes it does", 0)]
ANLI_MAX_TOKENS = 10
import os as _os
BATTERY_MAX_TOKENS = int(_os.environ.get("MAS_BATTERY_MAX_TOKENS", 8192))  # per batch, padded length x items


def battery_groups(items: list[dict], lens: list[int], tokenizer,
                   batch_size: int) -> list[list[int]]:
    """
    Consecutive item groups for score_battery, capped in items and in padded
    tokens (BATTERY_MAX_TOKENS), in frozen item order.

    A group never mixes choice lists (fix of 2026-09-29, LAB_RECORD E20):
    the scorer reads the choices of a group's first item for the whole
    group, and ARC mixes 3-, 4- and 5-option questions, so before this fix
    an item batched behind a head of a different size was scored over the
    wrong options.  `per` (sequences per item: the number of choices when
    any choice is multi-token, else 1) is therefore that of the group's own
    choice list.  On a set with a single choice list (every set but ARC-C
    and ARC-E) the groups are exactly those of the old rule, so those
    results are bit-identical.
    """
    def _per(ch):
        return len(ch) if any(len(tokenizer(c, add_special_tokens=False)
                                  ["input_ids"]) > 1 for c in ch) else 1

    per_of: dict = {}
    groups, cur, cur_max, cur_key, per = [], [], 0, None, 1
    for k, n in enumerate(lens):
        key = tuple(items[k].get("choices") or [])
        if key not in per_of:
            per_of[key] = _per(key)
        m = max(cur_max, n)
        if cur and (key != cur_key or len(cur) >= batch_size
                    or m * (len(cur) + 1) * per > BATTERY_MAX_TOKENS):
            groups.append(cur)
            cur, m = [], n
        if not cur:
            cur_key, per = key, per_of[key]
        cur.append(k)
        cur_max = m
    if cur:
        groups.append(cur)
    return groups


def score_battery(model, tokenizer, spec: dict, batch_size: int = 8,
                  progress=None, cfg=None, eos_ids=None, **_) -> list[dict]:
    """Known-answer battery (Buechel et al. 2025 App. E.2/E.3 formats, frozen
    by scripts/build_battery.py): context = shots header + query, no chat
    template.  Multiple choice: the continuation with the highest
    log-probability wins; when every choice is ONE token (" A".." D",
    " yes"/" no") that is the next-token logit at the last context position,
    one forward per item (identical to summing the continuation's log-prob).
    ANLI: greedy generation of up to 10 tokens, cut at "Input:", verdict read
    from the output's start."""
    dev = next(model.parameters()).device
    pad = tokenizer.pad_token_id
    items = spec["items"]
    hdr = spec.get("shots_header", "")
    # task names: arc_c, arc_e, hellaswag, boolq, mmlu(_nl), anli(_vp) by
    # choice log-prob; anli_gen generated.
    by_subj = spec.get("shots_by_subject")
    rows = []
    # Batches are capped in TOKENS as well as items: MMLU's longest 5-shot
    # contexts exceed 4k tokens, and a fixed item count ran out of memory.
    # Items are scored independently, so grouping does not change a result
    # (only bf16 padding numerics, E15); rows keep the frozen item order.
    lens = [len(tokenizer((by_subj[it["subject"]] if by_subj else hdr)
                          + it["query"])["input_ids"]) for it in items]
    groups = battery_groups(items, lens, tokenizer, batch_size)
    done_n = 0
    for grp in groups:
        chunk = [items[k] for k in grp]
        ctx = [(by_subj[it["subject"]] if by_subj else hdr) + it["query"]
               for it in chunk]
        if spec["task"] == "anli_gen":
            enc = tokenizer(ctx, return_tensors="pt", padding=True,
                            padding_side="left").to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=ANLI_MAX_TOKENS,
                                     do_sample=False, pad_token_id=pad,
                                     eos_token_id=eos_ids or None)
            for it, g in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
                txt = tokenizer.decode(g, skip_special_tokens=True).split("Input:")[0].strip()
                pred = next((lab for v, lab in ANLI_VERDICTS if txt.startswith(v)), -1)
                rows.append({"qid": it["qid"], "pred": pred, "gold": it["gold"],
                             "output": txt, "correct": pred == it["gold"],
                             "format_valid": pred != -1, "termination": "eos",
                             "n_tokens": int(len(g)), "noise_exposures": int(len(g))})
        else:
            ch = chunk[0]["choices"]      # one choice list per group
            assert all(it["choices"] == ch for it in chunk)
            cids = [tokenizer(c, add_special_tokens=False)["input_ids"] for c in ch]
            ids = [tokenizer(c)["input_ids"] for c in ctx]
            if all(len(c) == 1 for c in cids):
                L_ = max(len(x) for x in ids)
                t = torch.full((len(ids), L_), pad, dtype=torch.long)
                a = torch.zeros((len(ids), L_), dtype=torch.long)
                for j, x in enumerate(ids):
                    t[j, :len(x)] = torch.tensor(x)
                    a[j, :len(x)] = 1
                with torch.no_grad():
                    lg = model(input_ids=t.to(dev), attention_mask=a.to(dev)).logits
                last = torch.tensor([len(x) - 1 for x in ids], device=dev)
                scores = F.log_softmax(lg[torch.arange(len(ids), device=dev), last].float(), -1)[
                    :, [c[0] for c in cids]].tolist()
            else:
                seqs, lens = [], []
                for x in ids:
                    for c in cids:
                        seqs.append(x + c)
                        lens.append(len(c))
                lp = _cont_logprob(model, seqs, lens, pad)
                scores = [lp[j * len(cids):(j + 1) * len(cids)] for j in range(len(ids))]
            for it, sc in zip(chunk, scores):
                pred = int(max(range(len(sc)), key=lambda k: sc[k]))
                rows.append({"qid": it["qid"], "pred": pred, "gold": it["gold"],
                             "logprobs": [round(v, 4) for v in sc],
                             "correct": pred == it["gold"], "format_valid": True,
                             "termination": "eos", "n_tokens": 1,
                             "noise_exposures": 1})
        done_n += len(chunk)
        if progress:
            progress(done_n, len(items))
    return rows


TASKS = {"arc": score_arc, "ppl": score_ppl, "ifeval": score_ifeval,
         "gsm8k_tf": score_gsm8k_tf, "battery": score_battery}
