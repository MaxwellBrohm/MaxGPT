"""Does multi-card training work on this machine, with this PyTorch build?

One process per card, started the way the trainer is started. Each joins the process group,
takes part in an all-reduce and a broadcast on its own card, and runs a small model wrapped in
DistributedDataParallel forward and backward. The backend follows the device: NCCL for cuda,
XCCL for xpu (Intel GPUs), gloo for cpu. A minute on two cards answers the question before the
trainer is trusted with it.

    python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
        --nproc_per_node=2 scripts/ddp_probe.py --device xpu
"""
import argparse
import datetime
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="auto", help="cuda, xpu, cpu or auto")
    ap.add_argument("--backend", default="auto", help="nccl, xccl, gloo or auto (by device)")
    ap.add_argument("--timeout", type=int, default=180, help="seconds to wait for the other processes")
    ap.add_argument("--prealloc-gb", type=float, default=0.0,
                    help="fill this much card memory with tensors before the first collective (as a model does)")
    ap.add_argument("--model-config", default="",
                    help="build this config's model on the card before the first collective (the trainer's state)")
    ap.add_argument("--first", default="",
                    help="one collective to run before everything else, to see whether this backend survives it: "
                         "min3d / max3d / sum3d (float64, 3 values), sum0 (a 0-dim float32), bcast600 (600 int64 broadcast), "
                         "gather600 (600 int64 all-gather), sum600l (600 int64 summed)")
    ap.add_argument("--big-broadcast", action="store_true",
                    help="also broadcast a buffer of --mb MB (DistributedDataParallel does this with the whole model when it starts, unless told not to)")
    ap.add_argument("--mb", type=int, default=64, help="size in MB of the big all-reduce (a gradient bucket is 25 MB, a whole model's gradient 4,400)")
    args = ap.parse_args()

    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    kind = args.device
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
    backend = args.backend if args.backend != "auto" else {"cuda": "nccl", "xpu": "xccl"}.get(kind, "gloo")

    def say(msg: str) -> None:
        print(f"[ddp-probe {rank}/{world}] {msg}", flush=True)

    if kind == "cuda":
        torch.cuda.set_device(local)
        seen = torch.cuda.device_count()
    elif kind == "xpu":
        seen = torch.xpu.device_count()
        torch.xpu.set_device(local)
    else:
        seen = 0
    dev = torch.device(kind)
    say(f"torch {torch.__version__}, device {kind} (local card {local} of {seen} visible), backend {backend}")
    if world < 2:
        say("FAILED: start this with torch.distributed.run and at least two processes")
        return 1

    if backend == "xccl":
        # oneCCL pins its worker thread to a core of its own choosing, which a job confined to a few
        # cores does not own (pthread_create fails with EINVAL). Name one of this process's cores.
        # The list has one core per process on the node; each process takes its own entry.
        cores = sorted(os.sched_getaffinity(0))
        os.environ.setdefault("CCL_WORKER_COUNT", "1")
        os.environ.setdefault("CCL_WORKER_AFFINITY", ",".join(str(cores[i % len(cores)]) for i in range(world)))
        say(f"cores of this job: {cores}; oneCCL workers on cores {os.environ['CCL_WORKER_AFFINITY']}")
    t0 = time.time()
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=args.timeout))
    say(f"joined the group in {time.time() - t0:.1f} s")

    keep = []
    if args.prealloc_gb > 0:
        n_pieces = max(1, int(args.prealloc_gb * 10))
        keep = [torch.zeros(100 * 2**20 // 4, device=dev) for _ in range(n_pieces)]      # 100 MB each
        say(f"holding {n_pieces / 10:.1f} GB on the card before the first collective")
    if args.model_config:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from model.config import ModelConfig
        from model.model import MaxGPTUltra
        torch.manual_seed(0)
        keep.append(MaxGPTUltra(ModelConfig.from_yaml(args.model_config)).to(dev))
        say(f"a model of {keep[-1].num_params() / 1e6:.0f}M parameters is on the card before the first collective")
    if args.first:
        f = args.first
        if f in ("min3d", "max3d", "sum3d"):
            t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device=dev)
            dist.all_reduce(t, op={"min3d": dist.ReduceOp.MIN, "max3d": dist.ReduceOp.MAX, "sum3d": dist.ReduceOp.SUM}[f])
            exp = [1.0, 2.0, 3.0] if f != "sum3d" else [1.0 * world, 2.0 * world, 3.0 * world]
            ok = t.tolist() == exp
        elif f == "sum0":
            t = torch.tensor(2.5, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            ok = float(t) == 2.5 * world
        elif f == "bcast600":
            t = (torch.arange(600, dtype=torch.int64, device=dev) if rank == 0 else torch.zeros(600, dtype=torch.int64, device=dev))
            dist.broadcast(t, src=0)
            ok = int(t[-1]) == 599
        elif f == "gather600":
            t = torch.full((600,), rank, dtype=torch.int64, device=dev)
            outs = [torch.zeros(600, dtype=torch.int64, device=dev) for _ in range(world)]
            dist.all_gather(outs, t)
            ok = [int(o[0]) for o in outs] == list(range(world))
        elif f == "sum600l":
            t = torch.ones(600, dtype=torch.int64, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            ok = int(t[0]) == world
        else:
            say(f"FAILED: unknown --first {f}")
            return 1
        if not ok:
            say(f"FAILED: first collective {f} gave a wrong result")
            return 1
        if rank == 0:
            say(f"first collective {f}: ok")

    # 1. an all-reduce on the card: every rank contributes rank + 1
    t = torch.full((4,), float(rank + 1), device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    want = world * (world + 1) / 2
    if not bool((t == want).all()):
        say(f"FAILED: all-reduce gave {t.tolist()}, expected {want}")
        return 1

    # 2. a broadcast from rank 0, as the trainer does for its stop flag
    flag = torch.tensor([7 if rank == 0 else 0], dtype=torch.int32, device=dev)
    dist.broadcast(flag, src=0)
    if int(flag.item()) != 7:
        say(f"FAILED: broadcast delivered {int(flag.item())}, expected 7")
        return 1

    # 3. a float64 all-reduce (the trainer re-deals work between cards with one)
    v = torch.zeros(world, dtype=torch.float64, device=dev)
    v[rank] = 1.5
    dist.all_reduce(v, op=dist.ReduceOp.SUM)
    if v.tolist() != [1.5] * world:
        say(f"FAILED: float64 all-reduce gave {v.tolist()}")
        return 1

    # 3b. buffers the size of real gradients: small ones can work where big ones do not
    for mb in sorted({1, 25, args.mb}):
        n = mb * 2**20 // 4
        big = torch.full((n,), float(rank + 1), device=dev)
        t1 = time.time()
        dist.all_reduce(big, op=dist.ReduceOp.SUM)
        first, last = float(big[0]), float(big[-1])
        if first != want or last != want:
            say(f"FAILED: all-reduce of {mb} MB gave {first} and {last} at its ends, expected {want}")
            return 1
        if rank == 0:
            say(f"all-reduce of {mb} MB: {time.time() - t1:.3f} s")
        del big

    if args.big_broadcast:
        n = args.mb * 2**20 // 4
        big = torch.full((n,), 3.0 if rank == 0 else 0.0, device=dev)
        t1 = time.time()
        dist.broadcast(big, src=0)
        if float(big[0]) != 3.0 or float(big[-1]) != 3.0:
            say(f"FAILED: broadcast of {args.mb} MB delivered {float(big[0])} and {float(big[-1])}, expected 3.0")
            return 1
        if rank == 0:
            say(f"broadcast of {args.mb} MB: {time.time() - t1:.3f} s")
        del big

    # 4. DistributedDataParallel: the same model everywhere, different data, one averaged gradient
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 8)).to(dev)
    net = DDP(model, device_ids=[local] if kind == "cuda" else None, gradient_as_bucket_view=True,
              broadcast_buffers=False, find_unused_parameters=False)
    torch.manual_seed(100 + rank)
    x = torch.randn(64, 512, device=dev)
    amp = torch.autocast(device_type=kind, dtype=torch.bfloat16) if kind in ("cuda", "xpu") else torch.autocast("cpu", enabled=False)
    with net.no_sync():                       # the trainer accumulates several micro-batches before one synced backward
        with amp:
            net(x).float().pow(2).mean().backward()
    with amp:
        loss = net(x).float().pow(2).mean()
    loss.backward()
    g = torch.stack([p.grad.float().norm() for p in model.parameters()]).sum().reshape(1).double()
    lo, hi = g.clone(), g.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if not torch.isfinite(g).all() or float(hi - lo) > 1e-4 * max(1.0, float(hi)):
        say(f"FAILED: after the synced backward the gradients differ between cards ({float(lo)} to {float(hi)})")
        return 1

    dist.barrier()
    if rank == 0:
        say(f"OK: {world} processes, all-reduce, broadcast and a DDP backward agree (gradient norm {float(g):.4f})")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
