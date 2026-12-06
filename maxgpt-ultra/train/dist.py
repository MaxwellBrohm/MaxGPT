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
import sys
import time

import torch
import torch.distributed as dist


def pick_device(asked: str | None = None) -> str:
    """The device a script works on when none is named: an NVIDIA card, else an Intel one, else the CPU.
    Every entry script asks here. One that looked for NVIDIA cards only would, on a node of Intel cards,
    run on the CPU without a word."""
    if asked:
        return asked
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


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
        pin_xccl_workers(int(os.environ.get("LOCAL_WORLD_SIZE", world)))   # one core per process OF THIS NODE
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


def spans_nodes(environ=None) -> bool:
    """True when this process group has processes on more than one node. torchrun gives every
    process WORLD_SIZE (all of them) and LOCAL_WORLD_SIZE (those on its own node)."""
    env = os.environ if environ is None else environ
    world = int(env.get("WORLD_SIZE", "1"))
    return world > int(env.get("LOCAL_WORLD_SIZE", world))


def gradient_values(model: torch.nn.Module) -> int:
    """The gradient of `model` as a number of float32 values: what one DDP bucket for all of it holds."""
    total = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    return max(1, -(-total // 4))


def prove_exchange(n_values: int, device, pieces_mb: float = 0.0, settle: float = 1.0, tamper=None, spoil=None) -> dict:
    """One test exchange between the processes of this group: `n_values` float32 values through
    one all-reduce (pieces_mb 0) or through pieces of that many MB, and every value of what comes
    back compared with the sum it has to be (scripts/exchange_check.py has the arithmetic and its
    own tests). `failed` is on how many processes a value was wrong, the same number on every
    process; `wrong_here` and `mine` are what this process found. `tamper` and `spoil` are for tests."""
    from scripts import exchange_check as X
    dev = torch.device(device)

    def wait() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "xpu":
            torch.xpu.synchronize()

    per = max(1, int(pieces_mb * 2 ** 20) // 4) if pieces_mb else 0
    res = X.one_exchange(torch, dist, dev, rank(), world_size(), n_values, per=per, settle=settle,
                         tamper=tamper, spoil=spoil, wait=wait, barrier=barrier)
    now, waited, later = res["readings"]
    mine = (f"read at once: {X.describe(now)}; after waiting for the card: {X.describe(waited)}; "
            f"{settle:g} s later: {X.describe(later)}")
    empty = getattr(getattr(torch, dev.type, None), "empty_cache", None)    # the test buffers go back to the card
    if callable(empty):
        empty()
    return {"failed": res["failed"], "secs": res["secs"], "pieces": res["pieces"],
            "wrong_here": X.any_wrong(res["readings"]), "mine": mine}


ACROSS_NODES_LIMIT_MB = 4096   # one piece at or above 4 GiB came back wrong across nodes (5 Dec 2026)


def settle_bucket_setting(model: torch.nn.Module, setting, say=None, prove=None, environ=None):
    """The `ddp_bucket_mb` this process group really uses. Everything but "whole" comes back as
    it is. "whole" (the gradient as one piece of several GB) comes back only where it has just
    been shown to be exact, on the very cards of this job:

    - A group with processes on more than one node: RuntimeError. One piece above 4 GiB came back
      wrong across nodes on 4 Dec 2026 (docs/aces_field_notes.md, section 11); the setting is for
      one node.
    - Otherwise every process sends a test buffer as large as the gradient through one all-reduce
      and compares every value of what comes back (prove_exchange). Right on every process ->
      "whole".
    - Wrong on any process -> the same test in PyTorch's own pieces of 25 MB. Right -> None: DDP
      keeps its 25 MB, the job trains a little slower and says so. Wrong as well -> RuntimeError,
      because nothing these cards exchange could be trusted.

    The processes vote, so all of them reach the same answer. Not distributed -> the setting as
    it is (there is no exchange). Why per job: the proof made by hand covered one node of three
    kinds, and the cluster turned out to have more kinds than that.

    A group across nodes with a number above 25 MB: see _settle_across_nodes."""
    if not is_distributed():
        return setting
    whole = isinstance(setting, str) and setting.strip().lower() == "whole"
    numeric = isinstance(setting, (int, float)) and not isinstance(setting, bool) and setting > 25
    if not whole and not (numeric and spans_nodes(environ)):
        return setting
    say = say or (lambda line: print(line, flush=True))
    world = world_size()
    if numeric:
        # across nodes, pieces larger than PyTorch's own: proven on these nodes first (_settle_across_nodes)
        return _settle_across_nodes(model, float(setting), setting, say, prove or prove_exchange)
    if spans_nodes(environ):
        env = os.environ if environ is None else environ
        raise RuntimeError(f"ddp_bucket_mb: whole is for one node, and this group of {world} processes has "
                           f"{env.get('LOCAL_WORLD_SIZE')} on this one: across nodes one piece above 4 GiB came back wrong "
                           f"(docs/aces_field_notes.md, section 11). Take the setting out of the config for this run.")
    prove = prove or prove_exchange
    dev = next(model.parameters()).device
    n = gradient_values(model)
    size = f"{n:,} values ({n * 4 / 2 ** 20:,.0f} MB)"
    t0 = time.time()
    one = prove(n, dev, 0.0)
    if one["failed"] == 0:
        if is_main():
            say(f"[train] exchange check: one piece of {size} came back right in every value on all {world} "
                f"processes (the exchange took {one['secs']:.2f} s, the check {time.time() - t0:.1f} s), "
                f"so the gradient travels as one piece")
        return setting
    if one["wrong_here"]:
        say(f"[train r{rank()}] EXCHANGE CHECK, one piece of {size}: {one['mine']}")
    pieces = prove(n, dev, 25.0)
    if pieces["failed"] == 0:
        if is_main():
            say(f"[train] EXCHANGE CHECK FAILED: one piece of {size} came back with wrong values on {one['failed']} of "
                f"{world} processes. The same values in {pieces['pieces']} pieces of 25 MB came back right on all of them, "
                f"so ddp_bucket_mb: whole is set aside for this job and the gradient travels in pieces of 25 MB.")
        return None
    if pieces["wrong_here"]:
        say(f"[train r{rank()}] EXCHANGE CHECK, {pieces['pieces']} pieces of 25 MB: {pieces['mine']}")
    raise RuntimeError(f"the exchange between these cards is not exact: one piece of {size} came back wrong on "
                       f"{one['failed']} of {world} processes and pieces of 25 MB on {pieces['failed']}. "
                       f"Nothing trained here could be trusted.")


def _settle_across_nodes(model, mb: float, setting, say, prove):
    """A group that spans nodes, with pieces larger than PyTorch's own. Across nodes one piece of
    4 GiB or more came back wrong in most of its values, and pieces of 512 MB came back right
    (docs/aces_field_notes.md, 11). So a size at or above the line is refused, and any other is
    proven on these nodes first, the way the gradient will travel: right -> kept; wrong -> the
    same test in 25 MB pieces, which are used if right; both wrong -> the job stops."""
    world = world_size()
    if mb >= ACROSS_NODES_LIMIT_MB:
        raise RuntimeError(f"ddp_bucket_mb: {setting} for a group of {world} processes across nodes: a piece of "
                           f"{ACROSS_NODES_LIMIT_MB:,} MB or more came back wrong across nodes (docs/aces_field_notes.md, "
                           f"section 11). Use 512.")
    dev = next(model.parameters()).device
    n = gradient_values(model)
    size = f"{n:,} values ({n * 4 / 2 ** 20:,.0f} MB)"
    t0 = time.time()
    got = prove(n, dev, mb)
    if got["failed"] == 0:
        if is_main():
            say(f"[train] exchange check across nodes: {size} in {got['pieces']} pieces of {mb:g} MB came back right in "
                f"every value on all {world} processes (the exchange took {got['secs']:.2f} s, the check "
                f"{time.time() - t0:.1f} s), so the gradient travels in pieces of {mb:g} MB")
        return setting
    if got["wrong_here"]:
        say(f"[train r{rank()}] EXCHANGE CHECK, {got['pieces']} pieces of {mb:g} MB: {got['mine']}")
    small = prove(n, dev, 25.0)
    if small["failed"] == 0:
        if is_main():
            say(f"[train] EXCHANGE CHECK FAILED: {size} in pieces of {mb:g} MB came back with wrong values on "
                f"{got['failed']} of {world} processes across nodes. In {small['pieces']} pieces of 25 MB it came back "
                f"right on all of them, so ddp_bucket_mb: {setting} is set aside for this job and the gradient travels "
                f"in pieces of 25 MB (slow across nodes, but exact).")
        return None
    if small["wrong_here"]:
        say(f"[train r{rank()}] EXCHANGE CHECK, {small['pieces']} pieces of 25 MB: {small['mine']}")
    raise RuntimeError(f"the exchange between these nodes is not exact: {size} came back wrong on {got['failed']} of "
                       f"{world} processes in pieces of {mb:g} MB and on {small['failed']} in pieces of 25 MB. "
                       f"Nothing trained here could be trusted.")


def wrap_ddp(model: torch.nn.Module, bucket_mb=None):
    """DDP-wrap `model` when distributed; returns the module to run forward/backward through.
    Parameters are shared with `model`, so the optimizer / checkpoints keep using `model`.
    `bucket_mb` is the config's `ddp_bucket_mb` (see bucket_cap_mb), after settle_bucket_setting
    has had its say about "whole"."""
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


def cleanup(environ=None, leave=None) -> None:
    """The last thing an entry script does: leave the process group.

    A group of Intel cards over several nodes does not survive a normal exit. On 6 Dec 2026 (4 + 4
    cards on two nodes, PyTorch 2.15, XCCL over psm3) the trainer finished, destroyed its group, and
    then every process died with SIGSEGV while Python and the libraries were shutting down: nothing
    was lost, but the launcher reported a failed run, and the job chain reads that as a trial that did
    not pass. The same run ended with exit code 0 when every process, after one last barrier, left at
    once with os._exit(0). A group that had only exchanged a tensor ended cleanly either way, and so
    does any group on one node, so only this case leaves the short way: output flushed, the group not
    destroyed, no exit handlers run. Whatever must be on disk has to be there before this is called.
    `leave` stands in for os._exit in tests."""
    if not is_distributed():
        return
    if _flag_device() == "xpu" and spans_nodes(environ):
        barrier()                                        # nobody leaves while another still exchanges
        sys.stdout.flush()
        sys.stderr.flush()
        (leave or os._exit)(0)
        return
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
