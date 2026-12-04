"""How long does the gradient exchange take by itself, on Intel GPUs? One process per card on one
node, all-reduces the size of this model's gradient (1,093.4M float32 values) on buffers that stay
allocated between calls, as DistributedDataParallel's do: once as one buffer, once as 25 MB pieces.
The job must hold every Intel card of its node (docs/aces_field_notes.md, section 11).

    python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
        --nproc_per_node=8 scripts/exchange_bench.py --repeats 3

Settings of oneCCL are tried by setting them in the environment of that command. Keep to the ones
that change the host side (transport, workers, algorithm): on 4 Dec 2026 a setting that makes the
cards read each other's memory (CCL_SYCL_FORCE_PCIE=1) cost a shared node one of its cards."""
import argparse
import datetime
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--elements", type=int, default=1_093_400_000)
    ap.add_argument("--bucket-mb", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", default="one,buckets")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    cores = sorted(os.sched_getaffinity(0))
    os.environ.setdefault("CCL_WORKER_COUNT", "1")
    os.environ.setdefault("CCL_WORKER_AFFINITY", ",".join(str(cores[i % len(cores)]) for i in range(local_world)))

    import torch
    import torch.distributed as dist

    torch.xpu.set_device(local)
    dev = torch.device("xpu")

    def say(msg: str) -> None:
        if rank == 0:
            print(f"[bench {world}] {msg}", flush=True)

    t0 = time.time()
    dist.init_process_group(backend="xccl", timeout=datetime.timedelta(seconds=args.timeout))
    say(f"joined in {time.time() - t0:.1f} s")
    want = float(world * (world + 1) // 2)
    ok = True

    def check(t, what: str) -> bool:
        a, b, c = float(t[0]), float(t[t.numel() // 2]), float(t[-1])
        if a == b == c == want:
            return True
        print(f"[bench {world}] FAILED: {what} gave {a}, {b}, {c} on rank {rank}, expected {want}", flush=True)
        return False

    modes = [m for m in args.modes.split(",") if m]
    if "one" in modes:
        big = torch.empty(args.elements, dtype=torch.float32, device=dev)
        times = []
        for _ in range(args.repeats):
            big.fill_(float(rank + 1))
            torch.xpu.synchronize()
            dist.barrier()
            t1 = time.time()
            dist.all_reduce(big, op=dist.ReduceOp.SUM)
            torch.xpu.synchronize()
            times.append(time.time() - t1)
            ok = check(big, "one buffer") and ok
        say(f"one buffer of {args.elements * 4 / 2**20:.0f} MB: " + " ".join(f"{t:.2f}" for t in times) + " s")
        del big
    if "buckets" in modes:
        per = args.bucket_mb * 2**20 // 4
        nb = -(-args.elements // per)
        bufs = [torch.empty(per, dtype=torch.float32, device=dev) for _ in range(nb)]
        times = []
        for _ in range(args.repeats):
            for b in bufs:
                b.fill_(float(rank + 1))
            torch.xpu.synchronize()
            dist.barrier()
            t1 = time.time()
            for b in bufs:
                dist.all_reduce(b, op=dist.ReduceOp.SUM)
            torch.xpu.synchronize()
            times.append(time.time() - t1)
            ok = check(bufs[0], "the first piece") and check(bufs[-1], "the last piece") and ok
        say(f"{nb} buffers of {args.bucket_mb} MB: " + " ".join(f"{t:.2f}" for t in times) + " s")
        del bufs
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
