#!/usr/bin/env python
"""phase_c.py -- run the confirmatory manifest (Phase C) after the pre-registration.

    ../.venv/bin/python queue/phase_c.py [queue/confirmatory_draft.tsv]
"""
import os, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); MAS = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(MAS, "src"))
import queue_status as qs                                  # noqa: E402
from mas.harness.provenance import build_record            # noqa: E402

FROZEN_SIM_SRC = ("3afeff30", "7889e11a")   # frozen build; optimised build (decode-step CUDA graphs etc.)
MAX_PER_GPU, SETTLE, POLL = 2, 120, 60   # SETTLE: memory caps bound each job; floor-stop cells last ~2 min
MAX_PER_GPU_80 = 3     # 80 GB cards
MAX_TRIES = 2          # a failed cell is retried until it has failed this often
MANIFEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "confirmatory_draft.tsv")


def frozen_ok():
    build_record.cache_clear()      # lru_cached: without this a source change is never seen
    r = build_record()
    return r["sim_src"] in FROZEN_SIM_SRC and not r["git_dirty"], r


def mem_need():
    need = {}
    for l in open(os.path.join(HERE, "mem_need.tsv")):
        if l.startswith("#") or not l.strip():
            continue
        m, g = l.split()[:2]
        need[m] = float(g)
    return need


def allowed():
    for l in open(os.path.join(HERE, "gpu_budget.conf")):
        if l.strip().startswith("allowed_gpus"):
            return [int(x) for x in l.split("=")[1].split(",")]
    return []


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,uuid",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout
    me, st = os.getuid(), {}
    for l in q.strip().splitlines():
        i, tot, used, uuid = [x.strip() for x in l.split(",")]
        st[int(i)] = {"total": int(tot) / 1024, "free": (int(tot) - int(used)) / 1024,
                      "uuid": uuid, "foreign": False, "mine": 0}
    for l in apps.strip().splitlines():
        if not l.strip():
            continue
        uuid, pid = [x.strip() for x in l.split(",")]
        try:
            own = os.stat(f"/proc/{pid}").st_uid == me
        except FileNotFoundError:
            own = True
        for g in st.values():
            if g["uuid"] == uuid:
                if own:
                    g["mine"] += 1            # also counts cells of an earlier driver
                else:
                    g["foreign"] = True
    return st


def live_run_args():
    """Command lines of run_mas processes already running (any driver)."""
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "args="],
                         capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if "run_mas.py" in l and "--layer C" in l]


def fail_counts():
    import json
    n = {}
    for l in open(qs.REGISTRY, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r.get("status") == "failed" and r.get("run_id"):
            n[r["run_id"]] = n.get(r["run_id"], 0) + 1
    return n


def eligible_jobs(need):
    blocks = qs.read_manifest(MANIFEST)
    state = qs.registry_state()
    fails = fail_counts()
    rows, complete = qs.summarise(blocks, state)
    jobs = []
    for order, r in enumerate(rows):
        todo = r["pending"] + [c for c in r["failed"]
                               if fails.get(c[2], 0) < MAX_TRIES]
        if not todo or not qs.gate_ok(r, complete):
            continue
        b = r["block"]
        flags = "" if b["flags"] == "-" else b["flags"]
        for pid, seed, rid in todo:
            args = (f"--models {b['model']} --presets {pid} --seeds {seed} "
                    f"--layer {b['layer']} {flags}").strip()
            base = b["model"].replace("_t02", "")
            g = need.get(b["model"], need.get(base, 38.0))
            prio = 0 if b["block"].startswith("C0") else 1
            jobs.append(dict(rid=rid, label=f"{b['block']}_{pid}_s{seed}", need=g,
                             args=args, big=int(b["min_gb"]) >= 80,
                             key=(prio, order, seed)))
    jobs.sort(key=lambda j: j["key"])
    return jobs


def main():
    ok, rec = frozen_ok()
    if not ok:
        sys.exit(f"refusing: build is not the frozen one "
                 f"(sim_src {rec['sim_src']}, dirty {rec['git_dirty']})")
    print(f"{time.strftime('%F %H:%M')} phase C on frozen build "
          f"{rec['git_commit'][:8]} sim_src {rec['sim_src']}", flush=True)
    running, last, started = [], {}, set()
    while True:
        need = mem_need()                     # re-read: caps can be raised live
        for p, g, j in running:
            if p.poll() is not None:
                print(f"{time.strftime('%F %H:%M')} end {j['label']} gpu{g} "
                      f"rc={p.returncode}", flush=True)
                started.discard(j["rid"])     # registry now says done/failed
        running = [(p, g, j) for p, g, j in running if p.poll() is None]
        if not frozen_ok()[0]:
            print(f"{time.strftime('%F %H:%M')} build changed: no new launches; "
                  f"waiting for {len(running)} running", flush=True)
            time.sleep(POLL); continue
        live = live_run_args()
        jobs = [j for j in eligible_jobs(need) if j["rid"] not in started
                and not any(j["args"].split(" --layer")[0] in a for a in live)]
        if not jobs and not running:
            print(f"{time.strftime('%F %H:%M')} nothing eligible and nothing running; "
                  f"done (or blocked on failed gates)", flush=True)
            break
        st = gpu_state()
        for g in allowed():
            s = st.get(g)
            if not jobs or not s or s["foreign"]:
                continue
            cap_n = MAX_PER_GPU_80 if s["total"] >= 79 else MAX_PER_GPU
            if max(s["mine"], sum(1 for _, gg, _ in running if gg == g)) >= cap_n:
                continue
            if time.time() - last.get(g, 0) < SETTLE:
                continue
            fit = [j for j in jobs if j["need"] + 2 <= s["free"]
                   and (not j["big"] or s["total"] >= 79)]
            if not fit:
                continue
            j = fit[0]; jobs.remove(j); started.add(j["rid"])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="32",
                       MKL_NUM_THREADS="32", HF_HUB_OFFLINE="1",
                       MAS_MEM_CAP_GIB=str(int(j["need"])))
            log = open(os.path.join(MAS, "logs", "phase_c", f"{j['label']}.log"), "a")
            p = subprocess.Popen(["../.venv/bin/python", "run_mas.py"] + shlex.split(j["args"]),
                                 cwd=MAS, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            running.append((p, g, j)); last[g] = time.time()
            print(f"{time.strftime('%F %H:%M')} start {j['label']} gpu{g} "
                  f"({len(jobs)} eligible queued)", flush=True)
        time.sleep(POLL)


if __name__ == "__main__":
    main()
