#!/usr/bin/env python
"""
make_pcm_aihwkit_fixture.py -- reference tensors for gate
test_pcm_drift_aihwkit.py, produced by AIHWKit's OWN code.

aihwkit's compiled simulator is not needed: PCMLikeNoiseModel,
BaseNoiseModel, SinglePairConductanceConverter and GlobalDriftCompensation
are pure Python (torch + numpy).  This script copies those files verbatim
from the aihwkit 1.1.0 sdist into a throw-away package whose __init__ files
are empty (the real ones import the C++ extension), and runs them on CPU.

    curl -sSLO https://files.pythonhosted.org/packages/a5/e7/1f1ba5d9317e418d51c90f75ea3d1e1c1003ee87f95b31d2885c07799bb5/aihwkit-1.1.0.tar.gz
    # sha256 10315a8bfde7e35772a3ae0082fc0340f69b8ab61854dee7b81b1f0e82da0544
    CUDA_VISIBLE_DEVICES="" ../../../.venv_aihwkl/bin/python make_pcm_aihwkit_fixture.py aihwkit-1.1.0.tar.gz

Writes pcm_aihwkit_ref.pt next to this file.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import tempfile

SDIST_SHA256 = "10315a8bfde7e35772a3ae0082fc0340f69b8ab61854dee7b81b1f0e82da0544"
FILES = ["inference/noise/base.py", "inference/noise/pcm.py",
         "inference/converter/base.py", "inference/converter/conductance.py",
         "inference/compensation/base.py", "inference/compensation/drift.py"]
PKGS = ["", "inference", "inference/noise", "inference/converter",
        "inference/compensation"]
T_LIST = [0.0, 60.0, 3600.0, 86400.0, 30 * 86400.0, 365 * 86400.0]


def stage(sdist: str) -> str:
    h = hashlib.sha256(open(sdist, "rb").read()).hexdigest()
    if h != SDIST_SHA256:
        raise SystemExit(f"sdist sha256 {h} != {SDIST_SHA256}")
    root = tempfile.mkdtemp(prefix="aihwkit_ref_")
    with tarfile.open(sdist) as tf:
        for f in FILES:
            m = tf.getmember(f"aihwkit-1.1.0/src/aihwkit/{f}")
            dst = os.path.join(root, "aihwkit", f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as o:
                o.write(tf.extractfile(m).read())
    for p in PKGS:
        open(os.path.join(root, "aihwkit", p, "__init__.py"), "a").close()
    return root


def weights():
    import torch
    g = torch.Generator().manual_seed(2025)
    W = torch.randn(48, 40, generator=g) * 0.05
    W[0, :5] = 0.0                      # exact zeros (G = g_min on both)
    W[3, 7] = 0.9                       # outlier sets max|W|
    W[5, 2] = -0.9                      # tie for max|W| on the negative side
    return W


def main() -> int:
    sys.path.insert(0, stage(sys.argv[1]))
    import torch
    from aihwkit.inference.noise.pcm import PCMLikeNoiseModel
    from aihwkit.inference.converter.conductance import SinglePairConductanceConverter
    from aihwkit.inference.compensation.drift import GlobalDriftCompensation

    W = weights()
    comp = GlobalDriftCompensation()

    def readout(Wx):                    # ideal forward of the identity read-out
        return comp.readout(comp.get_readout_tensor(Wx.shape[1]) @ Wx.T)

    models = {
        "default": (lambda: PCMLikeNoiseModel(), {}),
        "custom": (lambda: PCMLikeNoiseModel(
            g_converter=SinglePairConductanceConverter(g_max=40.0, g_min=2.0),
            t_read=1e-6, t_0=10.0, prog_noise_scale=0.5, read_noise_scale=2.0,
            drift_scale=1.5),
            dict(g_max=40.0, g_min=2.0, t_read=1e-6, t_0=10.0,
                 prog_noise_scale=0.5, read_noise_scale=2.0, drift_scale=1.5)),
        "coeff": (lambda: PCMLikeNoiseModel(prog_coeff=[0.1, 0.5, -0.2], g_max=30.0),
                  dict(prog_coeff=[0.1, 0.5, -0.2], g_max=30.0)),
    }
    out = {"meta": {"aihwkit": "1.1.0", "sdist_sha256": SDIST_SHA256,
                    "torch": torch.__version__, "t_list": T_LIST},
           "W": W.clone(), "cases": {}}
    for ci, (name, (mk, kw)) in enumerate(models.items()):
        m = mk()
        torch.manual_seed(100 + ci)
        Wp, nus = m.apply_programming_noise(W.clone())
        case = {"kwargs": kw, "prog_seed": 100 + ci, "W_prog": Wp, "nu": nus,
                "drift": {}, "alpha": {}}
        for k, t in enumerate(T_LIST):
            s = 1000 * (ci + 1) + k
            torch.manual_seed(s)
            Wd = m.apply_drift_noise(Wp.clone(), [n.clone() for n in nus], t)
            case["drift"][t] = (s, Wd)
            case["alpha"][t] = comp.apply(comp.get_readout_tensor(Wd.shape[1]) @ Wd.T,
                                         readout(Wp))
        torch.manual_seed(7 + ci)
        case["apply_noise_3600"] = (7 + ci, m.apply_noise(W.clone(), 3600.0))
        try:
            m.apply_noise(W.clone(), 0.0)
            case["apply_noise_t0_raises"] = False
        except ValueError:
            case["apply_noise_t0_raises"] = True
        out["cases"][name] = case
    # all-zero tile: max|W| clipped at 1e-7
    m = PCMLikeNoiseModel()
    Z = torch.zeros(8, 6)
    torch.manual_seed(55)
    Zp, znu = m.apply_programming_noise(Z.clone())
    torch.manual_seed(56)
    Zd = m.apply_drift_noise(Zp.clone(), znu, 3600.0)
    out["zeros"] = {"W": Z, "W_prog": Zp, "nu": znu, "W_drift": Zd}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcm_aihwkit_ref.pt")
    torch.save(out, path)
    print("wrote", path, os.path.getsize(path), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
