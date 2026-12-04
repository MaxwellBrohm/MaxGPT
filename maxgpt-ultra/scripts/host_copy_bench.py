"""How fast does a gradient-sized buffer (1,093.4M float32 values, 4.2 GB) move between a card and
the host's memory: one card alone, and all the cards of a node at the same moment? Plain copies
through PyTorch, nothing passes from card to card. Every process starts each round at the same
wall-clock second (BENCH_START), so the copies of a round overlap.

    BENCH_START=$(( $(date +%s) + 50 )) python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d \
        --rdzv-endpoint=127.0.0.1:0 --nproc_per_node=8 scripts/host_copy_bench.py

Each process prints one line: seconds to copy up, to add another buffer on the host
(BENCH_THREADS threads, 2 unless set) and to copy back, for three rounds."""
import os
import sys
import time

import torch

local = int(os.environ.get("LOCAL_RANK", "0"))
world = int(os.environ.get("WORLD_SIZE", "1"))
start_at = float(os.environ["BENCH_START"])
threads = int(os.environ.get("BENCH_THREADS", "2"))
torch.set_num_threads(threads)
n = 1_093_400_000
torch.xpu.set_device(local)
dev = torch.device("xpu")
big = torch.full((n,), float(local + 1), dtype=torch.float32, device=dev)
torch.xpu.synchronize()
host = torch.zeros(n, dtype=torch.float32)             # touched now: no page faults inside the timing
other = torch.ones(n, dtype=torch.float32)
rounds = []
for r in range(3):
    while time.time() < start_at + r * 15:
        time.sleep(0.001)
    t = time.time()
    host.copy_(big)
    up = time.time() - t
    t = time.time()
    host.add_(other)                                   # a sum on the host, as an exchange through the host needs
    add = time.time() - t
    t = time.time()
    big.copy_(host)
    torch.xpu.synchronize()
    down = time.time() - t
    rounds.append((up, add, down))
ok = float(big[0]) == float(local + 1) + 3.0 and float(big[-1]) == float(local + 1) + 3.0
t = time.time()
fresh = big.cpu()                                      # a new host buffer: allocation and first touch are in the time
fresh_s = time.time() - t
print(f"[copy {world} r{local}] up/add/down s: " + ", ".join(f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in rounds)
      + f"; up into a new host buffer {fresh_s:.2f}; values {'ok' if ok else 'WRONG'}", flush=True)
