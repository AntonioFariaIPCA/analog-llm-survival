#!/usr/bin/env python3
"""
GPU burn-in on cuda:0: fill ~18 GB with a fixed pattern, then verify it and
run matmuls repeatedly for N minutes, reporting corruption or a crash (an
uncorrectable ECC error kills the process and cannot be caught).
Usage: tools_gpu_burnin.py [minutes, default 10]
"""
import sys
import time
import torch

GB = 1024 ** 3
TARGET_GB = 18
MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0

dev = torch.device("cuda:0")
free, total = torch.cuda.mem_get_info(dev)
print(f"gpu0: {free/GB:.1f} GB free of {total/GB:.1f} GB")

n = (TARGET_GB * GB) // 2  # bfloat16
print(f"allocating {TARGET_GB} GB as bfloat16 ...", flush=True)
try:
    buf = torch.empty(n, dtype=torch.bfloat16, device=dev)
except RuntimeError as e:
    print(f"ALLOCATION FAILED: {e}")
    sys.exit(2)

pattern = torch.tensor(1.5, dtype=torch.bfloat16, device=dev)
buf.fill_(pattern)
torch.cuda.synchronize()
print("filled; verifying in a loop", flush=True)

t0 = time.time()
it = 0
bad = 0
try:
    while time.time() - t0 < MINUTES * 60:
        it += 1
        # Chunked: a bool .sum() over 9.7e9 elements promotes to int64 and
        # would itself allocate 72 GB.
        wrong = 0
        CH = 512 * 1024 * 1024
        for off in range(0, buf.numel(), CH):
            wrong += int((buf[off:off + CH] != pattern).sum(dtype=torch.int32))
        if wrong:
            bad += 1
            print(f"  iter {it}: {wrong} CORRUPTED ELEMENTS", flush=True)
            buf.fill_(pattern)
        # Real arithmetic too: ECC faults often surface under compute, not
        # idle retention.
        a = buf[: 4096 * 4096].view(4096, 4096).clone()
        c = a @ a
        torch.cuda.synchronize()
        del c, a
        if it % 10 == 0:
            print(f"  iter {it}, {time.time()-t0:.0f}s, corruptions={bad}",
                  flush=True)
except RuntimeError as e:
    print(f"\nCRASHED after {it} iterations, {time.time()-t0:.0f}s:\n{e}")
    sys.exit(3)

print(f"\nsurvived {it} iterations over {time.time()-t0:.0f}s, "
      f"corruptions={bad}")
sys.exit(0 if bad == 0 else 1)
