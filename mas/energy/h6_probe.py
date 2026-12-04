#!/usr/bin/env python3
"""
Energy measurements for one model on one GPU (paper hypothesis H5).

Runs run_mas.py in-process on the clean model (preset `digital`: plain bf16
through the study's prompt / batching / decoding loop, no NoisyLinear) into a
separate out_root.

Two passes (--pass), run as separate processes over the same items:

  energy  uninstrumented; GPU board energy from NVML's cumulative energy
          counter (mJ), read right before and after run_one(), so model
          loading is excluded; plus idle power sampled before the pass.
  count   a TorchDispatchMode counts every matmul-family op (FLOPs from
          torch.utils.flop_counter's registry) and forward hooks on the
          linear layers that are analog in the confirmatory sweep cells
          (every language-tower nn.Linear, head included; no
          --digital_modules) count rows x K x N, DAC conversions (rows x K)
          and ADC conversions (rows x ceil(K/256) x N; realistic periphery =
          one ADC per 256-row K-tile per column).  Every other matmul is
          digital work; its operand bytes are counted as memory traffic.

Output: <out>/<model>.<pass>.json.

    python energy/h6_probe.py --model qwen35_4b --gpu 3 --pass energy \
        -- --n 64 <run_mas args>
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAS = os.path.dirname(HERE)


# ---- NVML via ctypes (pynvml is not installed in the study venv) ----------
class _NVML:
    def __init__(self, index: int):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.h = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(index), ctypes.byref(self.h)) == 0
        name = ctypes.create_string_buffer(96)
        self.lib.nvmlDeviceGetName(self.h, name, 96)
        self.name = name.value.decode()

    def energy_mj(self) -> int:
        e = ctypes.c_ulonglong()
        assert self.lib.nvmlDeviceGetTotalEnergyConsumption(
            self.h, ctypes.byref(e)) == 0
        return e.value

    def power_mw(self) -> int:
        p = ctypes.c_uint()
        assert self.lib.nvmlDeviceGetPowerUsage(self.h, ctypes.byref(p)) == 0
        return p.value

    def n_procs(self) -> int:
        n = ctypes.c_uint(0)
        # NVML_ERROR_INSUFFICIENT_SIZE (7) with n set is the normal answer.
        self.lib.nvmlDeviceGetComputeRunningProcesses_v3(
            self.h, ctypes.byref(n), None)
        return n.value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", type=int, required=True, help="physical index")
    ap.add_argument("--pass", dest="mode", choices=["energy", "count"],
                    required=True)
    ap.add_argument("--out", default=os.path.join(MAS, "artifacts_energy"))
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="-- then extra run_mas args")
    a = ap.parse_args()
    rest = [x for x in a.rest if x != "--"]

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    nv = _NVML(a.gpu)

    sys.path.insert(0, MAS)
    sys.path.insert(0, os.path.join(MAS, "src"))
    import torch
    import torch.nn as nn
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from torch.utils.flop_counter import flop_registry
    import run_mas
    import mas.harness.generate as gen
    from mas.noise.wrapper import is_language_tower

    rec = dict(model=a.model, gpu=a.gpu, gpu_name=nv.name, mode=a.mode,
               run_mas_args=rest, torch=torch.__version__)
    orig_run_one = gen.run_one

    def probe_run_one(model, tokenizer, cfg, dataset, verbose=True):
        if nv.n_procs() > 0:
            # Model already loaded by us: exactly 1 process expected.
            rec["procs_on_card_at_start"] = nv.n_procs()
        if a.mode == "energy":
            torch.cuda.synchronize()
            ps = []
            for _ in range(10):                      # idle power, 5 s
                ps.append(nv.power_mw()); time.sleep(0.5)
            rec["idle_w"] = sum(ps) / len(ps) / 1000
            e0, t0 = nv.energy_mj(), time.time()
            m = orig_run_one(model, tokenizer, cfg, dataset, verbose)
            torch.cuda.synchronize()
            rec["energy_j"] = (nv.energy_mj() - e0) / 1000
            rec["seconds"] = time.time() - t0
            rec["procs_on_card_at_end"] = nv.n_procs()
        else:
            m = _counted(model, tokenizer, cfg, dataset, verbose)
        rid = cfg.run_id
        rows = [json.loads(l) for l in open(os.path.join(
            cfg.out_root, "results", f"{rid}.jsonl"), encoding="utf-8")]
        rec.update(run_id=rid, n_items=len(rows),
                   gen_tokens=sum(r["n_tokens"] for r in rows),
                   accuracy=m.get("accuracy"), batch_size=cfg.batch_size,
                   budget_tokens=cfg.budget_tokens)
        return m

    def _counted(model, tokenizer, cfg, dataset, verbose):
        analog = {}                  # module -> name
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and is_language_tower(name):
                analog[mod] = name
        st = dict(depth=0, analog_macs=0, dac=0, adc=0, digital_macs=0,
                  digital_bytes=0, other_linear_macs=0)
        per_layer = {}

        def pre(mod, inp):
            st["depth"] += 1
            x = inp[0]
            K, N = mod.in_features, mod.out_features
            rows = x.numel() // K
            d = per_layer.setdefault(analog[mod], dict(K=K, N=N, rows=0))
            d["rows"] += rows
            st["dac"] += rows * K
            st["adc"] += rows * math.ceil(K / 256) * N

        def post(mod, inp, out):
            st["depth"] -= 1

        hs = []
        for mod in analog:
            hs.append(mod.register_forward_pre_hook(pre))
            hs.append(mod.register_forward_hook(post))

        class Count(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                pk = func._overloadpacket
                if pk in flop_registry:
                    fl = flop_registry[pk](*args, **kwargs, out_val=out)
                    macs = fl // 2
                    if st["depth"] > 0:
                        st["analog_macs"] += macs
                    else:
                        st["digital_macs"] += macs
                        flat, _ = tree_flatten((args, kwargs))
                        st["digital_bytes"] += sum(
                            t.numel() * t.element_size() for t in flat
                            if isinstance(t, torch.Tensor))
                return out

        try:
            with Count():
                m = orig_run_one(model, tokenizer, cfg, dataset, verbose)
        finally:
            for h in hs:
                h.remove()
        rec.update({k: v for k, v in st.items() if k != "depth"})
        rec["analog_layers"] = per_layer
        rec["analog_macs_from_shapes"] = sum(
            d["rows"] * d["K"] * d["N"] for d in per_layer.values())
        return m

    gen.run_one = probe_run_one
    run_mas.run_one = probe_run_one
    sys.argv = ["run_mas.py", "--models", a.model, "--presets", "digital",
                "--seeds", "0", "--layer", "E" if a.mode == "energy" else "K",
                "--out_root", os.path.join(a.out, "runs"),
                "--digital_modules",
                "head,attn_full,attn_linear,linear_gates,mlp"] + rest
    rc = run_mas.main()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.model}.{a.mode}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("H6PROBE", json.dumps({k: rec.get(k) for k in (
        "model", "mode", "energy_j", "gen_tokens", "n_items", "analog_macs",
        "digital_macs", "accuracy")}), flush=True)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
