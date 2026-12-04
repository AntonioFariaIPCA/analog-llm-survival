#!/usr/bin/env python
"""
Cheap weight-space screen for the Table 17 30 d / 1 y gap.  For a sample of
Phi-3 linears it programs a chip with the PCMLikeNoise port, drifts it to
1 min / 30 d / 1 y, applies a drift-compensation variant and reports
rho_W = ||W_eff - W|| / ||W|| pooled over the sample.  Reference pairs (row
preset, 10 chips): rho_W 0.139/0.199/0.219 <-> ARC-C 82.76/77.79/75.53;
Table 17 needs about 72.7 (30 d) and 58.9 (1 y).

usage: CUDA_VISIBLE_DEVICES=3 python xd2_proxy.py [--seeds 3] > log
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MAS, "src"))
from mas.noise.pcm_drift_aihwkit import PCMLikeNoise, global_drift_alpha  # noqa
from mas.noise.primitives import aihwkit_tiles  # noqa

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--microsoft--Phi-3-mini-4k-instruct/"
    "snapshots/ff07dc01615f8113924aed013115ab2abd32115b")
AGES = {"1min": 60.0, "1h": 3600.0, "1d": 86400.0, "30d": 30 * 86400.0,
        "365d": 365 * 86400.0}


def load_sample(layers=(0, 15, 31), lm_head=True, dev="cuda"):
    idx = json.load(open(f"{SNAP}/model.safetensors.index.json"))["weight_map"]
    names = []
    for l in layers:
        for p in ("self_attn.qkv_proj", "self_attn.o_proj",
                  "mlp.gate_up_proj", "mlp.down_proj"):
            names.append(f"model.layers.{l}.{p}.weight")
    if lm_head:
        names.append("lm_head.weight")
    out = {}
    for n in names:
        with safe_open(f"{SNAP}/{idx[n]}", "pt") as f:
            out[n] = f.get_tensor(n).to(dev).float()
    return out


def readout_alpha(Wp, Wt, noise, res, bound, gen):
    """GlobalDriftCompensation with aihwkit's tile forward in the loop: the
    one-hot read-out passes output noise (std `noise`, in the tile's
    normalised output units) and the ADC (step res*bound, clip +-bound)."""
    def ro(W):
        r = W + noise * torch.randn(W.shape, generator=gen, device=W.device)
        if res > 0:
            step = res * bound
            r = torch.round(r / step) * step
        r = r.clamp(-bound, bound)
        return r.abs().mean().clamp(min=1e-4)
    return ro(Wp) / ro(Wt)


def run_cfg(ws, cfg, seed, ages):
    """-> {age: (sum sq err, sum sq w)} pooled over the sample."""
    m = PCMLikeNoise(g_max=cfg.get("g_max", 25.0), t_0=cfg.get("t0", 20.0),
                     t_read=cfg.get("t_read", 250e-9),
                     prog_noise_scale=cfg.get("prog", 1.0),
                     read_noise_scale=cfg.get("read", 1.0),
                     drift_scale=cfg.get("drift", 1.0))
    if "sigscale" in cfg or "nuscale" in cfg:
        ss, ns = cfg.get("sigscale", 1.0), cfg.get("nuscale", 1.0)

        def dc(g_target, gen=None, _m=m):
            gr = torch.clamp(torch.abs(g_target / _m.g_max), min=1e-7)
            mu = (-0.0155 * torch.log(gr) + 0.0244).clamp(min=0.049, max=0.1)
            sg = (-0.0125 * torch.log(gr) - 0.0059).clamp(min=0.008, max=0.045)
            z = torch.randn(gr.shape, generator=gen, device=gr.device)
            return (mu * ns + ss * sg * z).abs()
        m.drift_coefficients = dc
    tile = cfg.get("tile", 0)
    scaling = cfg.get("scaling", "row")
    comp = cfg.get("comp", "global")
    dev = "cuda"
    gen = torch.Generator(device=dev)
    acc = {a: [0.0, 0.0] for a in ages}
    for li, (name, W) in enumerate(ws.items()):
        gen.manual_seed(seed * 1000 + li)
        Wq = W
        tiles = aihwkit_tiles(tuple(W.shape), tile, tile)
        progs = []
        for r0, r1, c0, c1 in tiles:
            w = Wq[r0:r1, c0:c1]
            if scaling == "row":
                sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
            elif scaling == "col":
                sc = w.abs().amax(dim=0, keepdim=True).clamp(min=1e-12)
            else:
                sc = None
            Wp, nus = m.program(w / sc if sc is not None else w, gen)
            progs.append((r0, r1, c0, c1, Wp, nus, sc))
        for a, t in ages.items():
            g2 = torch.Generator(device=dev)
            g2.manual_seed(seed * 7919 + li * 31 + int(t) % 9973)
            num = den = 0.0
            for r0, r1, c0, c1, Wp, nus, sc in progs:
                Wt = m.drift(Wp, nus, t, g2)
                if comp == "global":
                    Wt = Wt * global_drift_alpha(Wp, Wt)
                elif comp == "noisy":
                    Wt = Wt * readout_alpha(Wp, Wt, cfg["ro_noise"],
                                            cfg.get("ro_res", 1 / 510),
                                            cfg.get("ro_bound", 12.0), g2)
                elif comp == "percol":     # per output row (mean over dim 0 of readout)
                    al = (Wp.abs().mean(dim=1, keepdim=True).clamp(min=1e-4)
                          / Wt.abs().mean(dim=1, keepdim=True).clamp(min=1e-4))
                    Wt = Wt * al
                elif comp == "percol_in":  # per input column
                    al = (Wp.abs().mean(dim=0, keepdim=True).clamp(min=1e-4)
                          / Wt.abs().mean(dim=0, keepdim=True).clamp(min=1e-4))
                    Wt = Wt * al
                if sc is not None:
                    Wt = Wt * sc
                num += float(((Wt - Wq[r0:r1, c0:c1]) ** 2).sum())
                den += float((Wq[r0:r1, c0:c1] ** 2).sum())
            acc[a][0] += num
            acc[a][1] += den
    return {a: (v[0] / v[1]) ** 0.5 for a, v in acc.items()}


CANDS = {
    "base_row": dict(),
    "row_nocomp": dict(comp="none"),
    "row_tile512": dict(tile=512),
    "none_tile512": dict(tile=512, scaling="none"),
    "none_untiled": dict(scaling="none"),
    "col_untiled": dict(scaling="col"),
    "percol_out": dict(comp="percol"),
    "percol_in": dict(comp="percol_in"),
    "noisy_ro0.02": dict(comp="noisy", ro_noise=0.02),
    "noisy_ro0.06": dict(comp="noisy", ro_noise=0.06),
    "noisy_ro0.06_nores": dict(comp="noisy", ro_noise=0.06, ro_res=0),
    "noisy_ro0.10": dict(comp="noisy", ro_noise=0.10),
    "noisy_ro0.06_tile512": dict(comp="noisy", ro_noise=0.06, tile=512),
    "drift1.25": dict(drift=1.25),
    "drift1.5": dict(drift=1.5),
    "drift2": dict(drift=2.0),
    "read2": dict(read=2.0),
    "read4": dict(read=4.0),
    "read0": dict(read=0.0),
    "prog1.5": dict(prog=1.5),
    "prog2": dict(prog=2.0),
    "prog0": dict(prog=0.0),
    "t0_1": dict(t0=1.0),
    "t0_1e-3": dict(t0=1e-3),
    "t0_100": dict(t0=100.0),
    "sig1.5": dict(sigscale=1.5),
    "sig2": dict(sigscale=2.0),
    "sig3": dict(sigscale=3.0),
    "nu1.5": dict(nuscale=1.5),
    "col_tile512": dict(scaling="col", tile=512),
    "drift1.5_tile512": dict(drift=1.5, tile=512),
    "drift1.75": dict(drift=1.75),
    "t0_0.1": dict(t0=0.1),
    "t0_0.01": dict(t0=0.01),
    "drift1.4_tile512": dict(drift=1.4,tile=512),
    "gmax50": dict(g_max=50.0),
    "gmax12.5": dict(g_max=12.5),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--ages", nargs="*", default=["1min", "30d", "365d"])
    a = ap.parse_args()
    ws = load_sample()
    ages = {k: AGES[k] for k in a.ages}
    print("cand," + ",".join(ages), flush=True)
    for name, cfg in CANDS.items():
        if a.only and name not in a.only:
            continue
        rs = [run_cfg(ws, cfg, s, ages) for s in range(a.seeds)]
        print(name + "," + ",".join(f"{sum(r[k] for r in rs)/len(rs):.4f}"
                                    for k in ages), flush=True)
