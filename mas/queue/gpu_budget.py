#!/usr/bin/env python3
"""
gpu_budget.py -- cap how many GPUs this study holds at once (shared server).

Every lane asks for permission before it starts a block:

    gpu_budget.py acquire <gpu> [lane_pid]  blocks until the study is under
                                    budget, then claims <gpu> for the lane
    gpu_budget.py release <gpu> [lane_pid]  drops that lane's claim
    gpu_budget.py admit <gpu> <slots> <need_mib> <lane_pid>
                                    exit 0 if one more study cell may start on
                                    <gpu> now (see admit()), else exit 1
    gpu_budget.py status            what is in use, and the current limit


"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(HERE, "gpu_budget.conf")
CLAIMS = os.path.join(HERE, "claims")
LOCK = os.path.join(HERE, ".gpu_budget.lock")
POLL_S = 300
DEFAULTS = {"max_gpus_day": 2, "max_gpus_night": 3, "max_gpus_weekend": 3,
            "night": "20-08"}


def read_conf() -> dict:
    c = dict(DEFAULTS)
    try:
        with open(CONF, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "=" in line:
                    k, v = (x.strip() for x in line.split("=", 1))
                    c[k] = v
    except FileNotFoundError:
        pass
    return c


def limit_now(c: dict, now: dt.datetime | None = None) -> tuple[int, str]:
    now = now or dt.datetime.now()
    if now.weekday() >= 5:
        return int(c["max_gpus_weekend"]), "weekend"
    a, b = (int(x) for x in str(c["night"]).split("-"))
    h = now.hour
    night = (h >= a or h < b) if a > b else (a <= h < b)
    if night:
        return int(c["max_gpus_night"]), "night"
    return int(c["max_gpus_day"]), "day"


def _uuid_to_index() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout
    m = {}
    for line in out.strip().splitlines():
        i, u = (x.strip() for x in line.split(","))
        m[u] = int(i)
    return m


def study_gpus() -> set[int]:
    """GPUs running one of this user's run_mas.py processes."""
    idx = _uuid_to_index()
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout
    me = os.getuid()
    used = set()
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        u, pid = (x.strip() for x in line.split(","))
        try:
            if os.stat(f"/proc/{pid}").st_uid != me:
                continue
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "run_mas.py" in cmd and u in idx:
            used.add(idx[u])
    return used


def live_claims() -> dict[int, list[int]]:
    """gpu -> live lane pids (claims/gpu<N>.<pid>, or one-per-GPU claims/gpu<N>)."""
    os.makedirs(CLAIMS, exist_ok=True)
    out: dict[int, list[int]] = {}
    for fn in os.listdir(CLAIMS):
        if not fn.startswith("gpu"):
            continue
        p = os.path.join(CLAIMS, fn)
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            os.kill(int(rec["pid"]), 0)
            out.setdefault(int(fn[3:].split(".")[0]), []).append(int(rec["pid"]))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            try:
                os.remove(p)                      # stale: lane is gone
            except OSError:
                pass
    return out


def in_use() -> set[int]:
    return study_gpus() | set(live_claims())


def say(msg: str) -> None:
    print(f"{dt.datetime.now():%F %H:%M:%S} [budget] {msg}", flush=True)


def allowed(c: dict) -> set[int] | None:
    """The cards the study may use at all; None means any."""
    v = str(c.get("allowed_gpus", "")).strip()
    return {int(x) for x in v.split(",") if x.strip()} if v else None


def acquire(gpu: int, lane_pid: int) -> None:
    ok = allowed(read_conf())
    if ok is not None and gpu not in ok:
        say(f"gpu{gpu} is not in allowed_gpus {sorted(ok)} -- refusing")
        raise SystemExit(3)
    while True:
        with open(LOCK, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            used = in_use()
            lim, why = limit_now(read_conf())
            # Count the other cards the study holds.  This card may still be
            # finishing a previous block, but counting it as already held
            # would let lanes chain new blocks onto every card while over
            # budget.
            others = used - {gpu}
            if len(others) < lim:
                os.makedirs(CLAIMS, exist_ok=True)
                with open(os.path.join(CLAIMS, f"gpu{gpu}.{lane_pid}"), "w",
                          encoding="utf-8") as f:
                    json.dump({"pid": lane_pid, "since": time.time()}, f)
                say(f"gpu{gpu} granted ({len(others) + 1}/{lim} study GPUs, "
                    f"{why} limit)")
                return
        say(f"gpu{gpu} waiting: study already holds {sorted(others)} "
            f"on other cards = {len(others)}/{lim} ({why} limit); "
            f"next check in {POLL_S}s")
        time.sleep(POLL_S)


def release(gpu: int, lane_pid: int | None = None) -> None:
    """Drop one lane's claim (the caller's parent, i.e. the lane, by default)."""
    pid = lane_pid or os.getppid()
    for fn in (f"gpu{gpu}.{pid}", f"gpu{gpu}"):
        p = os.path.join(CLAIMS, fn)
        try:
            if fn == f"gpu{gpu}":             # one-per-GPU file: only if it is ours
                with open(p, encoding="utf-8") as f:
                    if int(json.load(f)["pid"]) != pid:
                        continue
            os.remove(p)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass


RESERVE_S = 600          # how long an admission holds its memory in reserve


def _card(gpu: int) -> tuple[int, int, int, int]:
    """(total MiB, used MiB, my run_mas processes, foreign processes)."""
    q = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.total,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip()
    total, used = (int(x) for x in q.split(","))
    apps = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.split()
    me, mine, foreign = os.getuid(), 0, 0
    for pid in apps:
        try:
            ours = os.stat(f"/proc/{pid}").st_uid == me
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            ours, cmd = False, ""
        # Study cells: run_mas.py and the cross-check drivers in crosscheck/.
        if ours and ("run_mas.py" in cmd or "/crosscheck/" in cmd
                     or cmd.startswith("crosscheck/")
                     or " crosscheck/" in cmd):
            mine += 1
        else:
            foreign += 1
    return total, used, mine, foreign


def admit(gpu: int, slots: int, need_mib: int, lane_pid: int) -> bool:

    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        total, used, mine, foreign = _card(gpu)
        now = time.time()
        reserved, n_res = 0, 0
        os.makedirs(CLAIMS, exist_ok=True)
        for fn in os.listdir(CLAIMS):
            if not fn.startswith(f"reserve_gpu{gpu}."):
                continue
            p = os.path.join(CLAIMS, fn)
            # A lane runs one cell at a time: when it asks again, its own
            # earlier reservation belongs to a cell that has finished.
            if fn == f"reserve_gpu{gpu}.{lane_pid}":
                try:
                    os.remove(p)
                except OSError:
                    pass
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    rec = json.load(f)
                os.kill(int(rec["pid"]), 0)
                if now - float(rec["t"]) > RESERVE_S:
                    raise OSError("expired")
                reserved += int(rec["mib"])
                n_res += 1
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                try:
                    os.remove(p)
                except OSError:
                    pass
        free = total - used - reserved
        ok = foreign == 0 and mine + n_res < slots and free >= need_mib
        say(f"gpu{gpu} admit? study cells {mine}+{n_res} reserved / {slots} "
            f"slots, foreign {foreign}, free {free} MiB vs need {need_mib} "
            f"-> {'YES' if ok else 'no'}")
        if ok:
            with open(os.path.join(CLAIMS, f"reserve_gpu{gpu}.{lane_pid}"),
                      "w", encoding="utf-8") as f:
                json.dump({"pid": lane_pid, "mib": need_mib, "t": now}, f)
        return ok


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "acquire":
        acquire(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3
                else os.getppid())
    elif cmd == "release":
        release(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3
                else None)
    elif cmd == "admit":
        return 0 if admit(int(sys.argv[2]), int(sys.argv[3]),
                          int(sys.argv[4]), int(sys.argv[5])) else 1
    elif cmd == "status":
        lim, why = limit_now(read_conf())
        ok = allowed(read_conf())
        print(f"study GPUs in use: {sorted(study_gpus())}; "
              f"claimed by lanes: {live_claims()}; limit now: {lim} ({why}); "
              f"allowed: {sorted(ok) if ok is not None else 'any'}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
