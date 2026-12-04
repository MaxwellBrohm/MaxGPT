"""Multi-GPU plumbing: one process per GPU, PyTorch DistributedDataParallel (DDP).

Launch with torchrun and every process joins here:

    torchrun --standalone --nproc_per_node=8 scripts/train.py ...

Each rank holds a full copy of the model and trains on its own slice of every
optimizer step's data; DDP averages the gradients across ranks before the optimizer
step, so the update is mathematically the single-GPU update over the same data, just
computed on N cards at once. Not launched under torchrun -> plain single process, and
every helper here becomes a no-op. NCCL on CUDA, XCCL (oneCCL) on Intel GPUs ("xpu"), gloo
on CPU (tests).
"""
from __future__ import annotations

import datetime
import os

import torch
import torch.distributed as dist


def init_distributed(device: str | None = None) -> dict:
    """Join the torchrun process group if we were launched by torchrun; else single-process.
    `device` is what the model will run on ("cuda" -> NCCL and pin this process to its card,
    LOCAL_RANK, so a plain "cuda" means the right one; "xpu" -> XCCL, pinned the same way;
    "cpu" -> gloo, even on a GPU box)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1 or "RANK" not in os.environ:
        return {"rank": 0, "world": 1, "local_rank": 0, "distributed": False}
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    on_cuda = (device == "cuda") if device else torch.cuda.is_available()
    on_xpu = device == "xpu"
    backend = "nccl" if on_cuda else ("xccl" if on_xpu else "gloo")
    if on_cuda:
        torch.cuda.set_device(local_rank)
    elif on_xpu:
        torch.xpu.set_device(local_rank)
        pin_xccl_workers(world)
    # a long timeout: rank 0 alone runs eval + checkpoint saves while the others wait at the
    # next all-reduce, and a 1B checkpoint to a busy shared disk can take a while
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=60))
    return {"rank": rank, "world": world, "local_rank": local_rank, "distributed": True}


def pin_xccl_workers(n_procs: int, environ=None, cores=None) -> None:
    """oneCCL starts a worker thread per process and pins it to a core of its own choosing. In a
    job that is confined to a few cores it picks one the job does not own, and the first
    collective dies with "pthread_create returns 22". So the processes name the job's own cores:
    CCL_WORKER_AFFINITY is one list for the whole node, one core per process (each process takes
    its own entry), repeated from the start when there are fewer cores than processes. One worker
    per process. Whatever the environment already says is left alone."""
    env = os.environ if environ is None else environ
    if cores is None:
        try:
            cores = sorted(os.sched_getaffinity(0))
        except AttributeError:                      # not Linux
            return
    if not cores or n_procs < 1:
        return
    env.setdefault("CCL_WORKER_COUNT", "1")
    env.setdefault("CCL_WORKER_AFFINITY", ",".join(str(cores[i % len(cores)]) for i in range(n_procs)))


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_main() -> bool:
    return rank() == 0


def _flag_device() -> str:
    if is_distributed():
        backend = dist.get_backend()
        if backend == "nccl":
            return "cuda"
        if backend == "xccl":
            return "xpu"
    return "cpu"


def barrier() -> None:
    if is_distributed():
        if _flag_device() == "cuda":
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """Average a tensor across ranks in place (no-op single-process)."""
    if is_distributed():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= world_size()
    return t


def broadcast_flag(flag: bool) -> bool:
    """Rank 0's decision, delivered to everyone (stop / pause must be unanimous or the
    ranks desync at the next collective)."""
    if not is_distributed():
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=_flag_device())
    dist.broadcast(t, src=0)
    return bool(int(t.item()))


def bucket_cap_mb(model: torch.nn.Module, setting):
    """What DistributedDataParallel gets as its bucket size, from the config's `ddp_bucket_mb`.
    DDP sends the gradient to the other cards in pieces ("buckets", 25 MB each unless told
    otherwise). Nothing set -> None, PyTorch's own size. A number -> that many MB. "whole" ->
    big enough for the whole gradient of this model, so it travels as one piece. The result of
    training does not depend on it: every value is still the sum over the cards. The time does,
    see docs/aces_field_notes.md section 11."""
    if setting is None or setting == "":
        return None
    if isinstance(setting, str):
        if setting.strip().lower() != "whole":
            raise ValueError(f"ddp_bucket_mb must be a number of MB above 0 or the word whole, not {setting!r}")
        total = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        return float(-(-total // 2 ** 20) + 1)
    if isinstance(setting, bool) or not isinstance(setting, (int, float)) or not 0 < setting < float("inf"):
        raise ValueError(f"ddp_bucket_mb must be a number of MB above 0 or the word whole, not {setting!r}")
    return float(setting)


def wrap_ddp(model: torch.nn.Module, bucket_mb=None):
    """DDP-wrap `model` when distributed; returns the module to run forward/backward through.
    Parameters are shared with `model`, so the optimizer / checkpoints keep using `model`.
    `bucket_mb` is the config's `ddp_bucket_mb` (see bucket_cap_mb)."""
    if not is_distributed():
        return model
    from torch.nn.parallel import DistributedDataParallel as DDP
    cap = bucket_cap_mb(model, bucket_mb)
    size = {} if cap is None else {"bucket_cap_mb": cap}
    on_cuda = next(model.parameters()).is_cuda          # decide by where the MODEL lives, not the box
    dev_ids = [torch.cuda.current_device()] if on_cuda else None
    if next(model.parameters()).device.type == "xpu":
        # Intel GPUs: DDP's own start-up check (it compares the parameter shapes across the
        # processes with an integer collective) crashes inside oneCCL for a model of this size
        # (segmentation fault in _verify_param_shape_across_processes, torch 2.15, oneCCL 2022.1).
        # So DDP is told not to sync at start, and the check is made here instead with the kind
        # of collective that works there. Every process builds the model from the same seed or
        # loads the same checkpoint, so there is nothing to copy; this proves it.
        verify_same_weights(model)
        return DDP(model, device_ids=None, gradient_as_bucket_view=True, broadcast_buffers=False,
                   find_unused_parameters=False, init_sync=False, **size)
    # gradient_as_bucket_view: the all-reduce buckets ARE the .grad tensors (no second copy);
    # broadcast_buffers off: the only buffers are the RoPE tables, identical everywhere already
    return DDP(model, device_ids=dev_ids, gradient_as_bucket_view=True, broadcast_buffers=False,
               find_unused_parameters=False, **size)


def weight_fingerprint(model: torch.nn.Module) -> torch.Tensor:
    """Three numbers that differ when two copies of a model differ: how many values it has, their
    sum and the sum of their magnitudes (float64, on the model's device)."""
    dev = next(model.parameters()).device
    n = torch.zeros((), dtype=torch.float64, device=dev)
    total = torch.zeros((), dtype=torch.float64, device=dev)
    mag = torch.zeros((), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for t in list(model.parameters()) + list(model.buffers()):
            if not t.is_floating_point():
                continue
            v = t.detach().double()
            n += v.numel()
            total += v.sum()
            mag += v.abs().sum()
    return torch.stack([n, total, mag])


def verify_same_weights(model: torch.nn.Module, rel_tol: float = 1e-9) -> None:
    """Raise unless every process holds the same weights (no-op single-process). The fingerprints
    are compared with a MIN and a MAX all-reduce, so every process reaches the same verdict."""
    if not is_distributed():
        return
    fp = weight_fingerprint(model)
    lo, hi = fp.clone(), fp.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if not fingerprints_agree(lo.tolist(), hi.tolist(), rel_tol):
        raise RuntimeError(f"the processes did not start from the same weights (fingerprints from {lo.tolist()} "
                           f"to {hi.tolist()}): same seed and same checkpoint on every process?")


def fingerprints_agree(lo: list, hi: list, rel_tol: float = 1e-9) -> bool:
    """True when the smallest and the largest fingerprint across the processes are the same, to
    within rounding (the sums are made in a different order on no two cards of the same kind)."""
    for a, b in zip(lo, hi):
        if not (a == a and b == b):                      # NaN anywhere: not the same
            return False
        if abs(b - a) > rel_tol * max(1.0, abs(a), abs(b)):
            return False
    return True


def cleanup() -> None:
    if is_distributed():
        dist.destroy_process_group()


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    """Sum a tensor across ranks in place (no-op single-process)."""
    if is_distributed():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def reduce_device() -> str:
    """Where a tensor must live to take part in a collective (cuda under NCCL, xpu under XCCL,
    cpu under gloo)."""
    return _flag_device()
