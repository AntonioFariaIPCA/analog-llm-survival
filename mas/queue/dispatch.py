#!/usr/bin/env python
"""dispatch.py JOBS.tsv -- keep the allowed GPUs busy with a list of run_mas
jobs. """
import os, shlex, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); MAS = os.path.dirname(HERE)
MAX_PER_GPU, SETTLE = 3, 90
jobs = []
for l in open(sys.argv[1]):
    if l.startswith("#") or not l.strip(): continue
    f = l.rstrip("\n").split("\t")
    lab, need, args = f[:3]
    only = {int(x) for x in f[3].split(",")} if len(f) > 3 and f[3].strip() else None
    jobs.append((lab, float(need), args, only))
jobs.sort(key=lambda j: -j[1])

def allowed():
    for l in open(os.path.join(HERE, "gpu_budget.conf")):
        if l.strip().startswith("allowed_gpus"):
            return [int(x) for x in l.split("=")[1].split(",")]
def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,uuid",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout
    me, st = os.getuid(), {}
    for l in q.strip().splitlines():
        i, tot, used, uuid = [x.strip() for x in l.split(",")]
        st[int(i)] = {"free": (int(tot) - int(used)) / 1024, "uuid": uuid, "foreign": False}
    for l in apps.strip().splitlines():
        if not l.strip(): continue
        uuid, pid = [x.strip() for x in l.split(",")]
        try: own = os.stat(f"/proc/{pid}").st_uid == me
        except FileNotFoundError: own = True
        for g in st.values():
            if g["uuid"] == uuid and not own: g["foreign"] = True
    return st

running, last = [], {}
while jobs or running:
    for p, g, j in running:
        if p.poll() is not None:
            print(f"{time.strftime('%H:%M')} end {j[0]} on gpu{g} rc={p.returncode}", flush=True)
    running = [(p, g, j) for p, g, j in running if p.poll() is None]
    st = gpu_state()
    for g in allowed():
        if not jobs: break
        s = st.get(g)
        if not s or s["foreign"]: continue
        if sum(1 for _, gg, _ in running if gg == g) >= MAX_PER_GPU: continue
        if time.time() - last.get(g, 0) < SETTLE: continue
        fit = [j for j in jobs if j[1] + 2 <= s["free"] and (j[3] is None or g in j[3])]
        if not fit: continue
        lab, need, args, _ = j = fit[0]; jobs.remove(j)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="8",
                   HF_HUB_OFFLINE="1", MAS_MEM_CAP_GIB=str(int(need)))
        log = open(os.path.join(MAS, "logs", f"disp_{lab}.log"), "a")
        p = subprocess.Popen(["../.venv/bin/python", "run_mas.py"] + shlex.split(args),
                             cwd=MAS, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        running.append((p, g, j)); last[g] = time.time()
        print(f"{time.strftime('%H:%M')} start {lab} on gpu{g} ({len(jobs)} queued)", flush=True)
    time.sleep(20)
print(f"{time.strftime('%H:%M')} queue empty, all jobs finished", flush=True)
