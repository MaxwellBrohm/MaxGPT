"""Is the exchange of the gradient exact? One process per card, as in training.

Every process fills a buffer with whole numbers that depend on the position and on the process,
the buffers are all-reduced (summed) the way DistributedDataParallel does it, and EVERY value of
the result is compared with the sum it has to be. The numbers are small whole numbers, so the sum
is exact in float32 whatever the order of the additions: one value that differs is an error of
the exchange and of nothing else.

Why this exists: on 4 Dec 2026 an all-reduce of 4,400 MB across two nodes came back with a wrong
value at its far end, on every process, while its first value was right. A check of the first,
middle and last value (scripts/exchange_bench.py) cannot vouch for a buffer, and neither can a
buffer that holds the same number everywhere (it would hide data that arrived in the wrong place).

    python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
        --nproc_per_node=8 scripts/exchange_check.py

Each result is compared three times: at once when the all-reduce returns (what the optimizer
would read), after waiting for the card, and again after --settle seconds. A value that is wrong
at first and right later was read before the library had finished; one that stays wrong is wrong.

--sizes takes buffer sizes as numbers of values, or with a unit (25MB, 4096MB+1024 for 1,024
values more than 4,096 MB); "grad" is this model's gradient (1,093,434,943 values, 4,171.1 MB).
--pieces-mb checks the same number of values as pieces of that size, one all-reduce each, which
is what DDP does with its default of 25 MB. --break rank:part corrupts one process's buffer on
purpose after the fill (part: head, middle or tail), to show that the check sees it; a third
field, rank:part:one or rank:part:pieces, does it in that one of the two modes only.

Exit code 0 when every value of every result was right at all three readings, 1 when any was
not, 2 for a bad argument.
On a machine without Intel GPUs it runs on the CPU with the gloo backend (for its own tests).

The trainer makes the same check on its own cards before it sends its gradient as one piece
(settle_bucket_setting in train/dist.py calls one_exchange below), so nothing here may need more
than the standard library before main() runs."""
import argparse
import datetime
import os
import sys
import time

GRAD_VALUES = 1_093_434_943          # trainable values of the 1.09B model (configs/ultra_h100.yaml)
MOD = 1021                           # the position pattern repeats every 1,021 values (a prime)
STRIDE = 7919                        # and is shifted by this much from one process to the next
CHUNK = 1 << 26                      # values handled at a time (256 MB of float32); --chunk changes it


def parse_size(text: str) -> int:
    """'grad', '6553600', '25MB', '4096MB+1024', '4096MB-1024' -> a number of float32 values."""
    t = text.strip().lower()
    if t == "grad":
        return GRAD_VALUES
    extra = 0
    for sign in ("+", "-"):
        if sign in t:
            t, rest = t.split(sign, 1)
            extra = int(rest) * (1 if sign == "+" else -1)
            break
    n = int(t[:-2]) * 2 ** 20 // 4 if t.endswith("mb") else int(t)
    n += extra
    if n < 1:
        raise ValueError(f"a buffer needs at least one value: {text!r}")
    return n


def pattern(torch, start: int, stop: int, rank: int, device):
    """What process `rank` puts at positions [start, stop): whole numbers from 1 to MOD + rank."""
    idx = torch.arange(start, stop, device=device, dtype=torch.int64)
    return ((idx + STRIDE * rank) % MOD + rank + 1).to(torch.float32)


def expected(torch, start: int, stop: int, world: int, device):
    """The sum over all processes at positions [start, stop)."""
    out = torch.zeros(stop - start, device=device, dtype=torch.float32)
    for r in range(world):
        out += pattern(torch, start, stop, r, device)
    return out


def fill(torch, buf, rank: int, offset: int = 0, chunk: int = 0) -> None:
    n = buf.numel()
    chunk = chunk or CHUNK
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        buf[s:e] = pattern(torch, offset + s, offset + e, rank, buf.device)


def compare(torch, buf, world: int, offset: int = 0, chunk: int = 0) -> dict:
    """Every value of `buf` against the sum it has to be. Returns how many differ, the first and
    last position that does, and what was found and expected there."""
    n = buf.numel()
    chunk = chunk or CHUNK
    bad, first, last, sample = 0, None, None, None
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        want = expected(torch, offset + s, offset + e, world, buf.device)
        ne = buf[s:e] != want
        c = int(ne.sum())
        if c:
            u = ne.to(torch.uint8)
            i0 = int(u.argmax())
            i1 = (e - s) - 1 - int(u.flip(0).argmax())
            if first is None:
                first = s + i0
                sample = (s + i0, float(buf[s + i0]), float(want[i0]))
            last = s + i1
            bad += c
        del want, ne
    return {"bad": bad, "first": first, "last": last, "sample": sample, "n": n}


def three_readings(read, wait, settle: float, sleep=time.sleep) -> list:
    """`read()` three times: at once (what the optimizer would get), after `wait()` (the card has
    finished what it was given), and once more after `settle` seconds and another wait."""
    now = read()
    wait()
    waited = read()
    sleep(settle)
    wait()
    return [now, waited, read()]


def any_wrong(readings: list) -> bool:
    """A result counts as wrong when any reading of it had a wrong value: one that is right at
    first and wrong later is as bad as the other way round."""
    return any(r["bad"] for r in readings)


def describe(res: dict) -> str:
    if not res["bad"]:
        return "every value right"
    i, got, want = res["sample"]
    return (f"{res['bad']:,} of {res['n']:,} values WRONG, from position {res['first']:,} to {res['last']:,} "
            f"(at {i:,}: {got:g} where {want:g} was due)")


def cuts(n: int, per: int = 0) -> list:
    """The borders of the pieces `n` values travel in: one piece (per == 0) or pieces of `per` values."""
    if per <= 0:
        return [(0, n)]
    return [(s, min(n, s + per)) for s in range(0, n, per)]


def compare_parts(torch, parts, world: int, chunk: int = 0) -> dict:
    """compare() over several buffers that together are one run of positions: `parts` is a list of
    (position of the buffer's first value, buffer)."""
    tot = {"bad": 0, "first": None, "last": None, "sample": None, "n": 0}
    for off, b in parts:
        r = compare(torch, b, world, offset=off, chunk=chunk)
        tot["n"] += r["n"]
        if r["bad"]:
            tot["bad"] += r["bad"]
            if tot["first"] is None:
                tot["first"] = off + r["first"]
                tot["sample"] = (off + r["sample"][0], r["sample"][1], r["sample"][2])
            tot["last"] = off + r["last"]
    return tot


def one_exchange(torch, dist, dev, rank: int, world: int, n: int, per: int = 0, settle: float = 2.0,
                 chunk: int = 0, tamper=None, spoil=None, wait=None, barrier=None, bufs=None) -> dict:
    """`n` float32 values through one all-reduce (per == 0) or one all-reduce per piece of `per`
    values, every value of the result compared three times (three_readings), and a vote of all the
    processes of the group. Every process of the group has to call this with the same sizes.

    `tamper(bufs)` runs after the fill (--break and the tests corrupt a buffer there, which every
    process then sees in the sum) and `spoil(bufs)` after the all-reduce (a test's stand-in for a
    result that is damaged on one process only). `wait()` waits for the card, `barrier()` lines
    the processes up before the clock starts, and `bufs` are buffers to use again (one per piece)
    instead of new ones. Returns this process's three readings, on how many processes a value was
    wrong (the same number everywhere), the seconds the all-reduce call(s) took, and the number of
    pieces."""
    wait = wait or (lambda: None)
    borders = cuts(n, per)
    if bufs is None:
        bufs = [torch.empty(e - s, dtype=torch.float32, device=dev) for s, e in borders]
    for (s, e), b in zip(borders, bufs):
        fill(torch, b, rank, offset=s, chunk=chunk)
    if tamper is not None:
        tamper(bufs)
    wait()
    (barrier or dist.barrier)()
    t0 = time.time()
    for b in bufs:
        dist.all_reduce(b, op=dist.ReduceOp.SUM)
    secs = time.time() - t0
    if spoil is not None:
        spoil(bufs)
    parts = [(s, b) for (s, e), b in zip(borders, bufs)]
    readings = three_readings(lambda: compare_parts(torch, parts, world, chunk=chunk), wait, settle)
    vote = torch.tensor([1.0 if any_wrong(readings) else 0.0], device=dev)
    dist.all_reduce(vote, op=dist.ReduceOp.SUM)
    return {"readings": readings, "failed": int(vote.item()), "secs": secs, "pieces": len(bufs)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default="grad", help="buffers to all-reduce in one piece, with commas between them")
    ap.add_argument("--pieces-mb", type=float, default=25.0, help="also check the first size as pieces of this many MB (0: skip)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--settle", type=float, default=2.0, help="seconds before the third reading")
    ap.add_argument("--break", dest="brk", default="",
                    help="rank:part[:one|pieces], corrupt that process's buffer on purpose (head, middle, tail)")
    ap.add_argument("--backend", default="auto", help="xccl, gloo or auto")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="values filled and compared at a time")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()
    sizes = [parse_size(x) for x in args.sizes.split(",") if x.strip()]
    brk_rank, brk_part, brk_mode = None, None, ""
    if args.brk:                                  # refused before the group is joined, with the exit code of a bad argument (2)
        fields = args.brk.split(":")
        if (len(fields) not in (2, 3) or not fields[0].isdigit() or fields[1] not in ("head", "middle", "tail")
                or (len(fields) == 3 and fields[2] not in ("one", "pieces"))):
            ap.error(f"--break takes rank:part or rank:part:mode (part: head, middle, tail; mode: one, pieces), not {args.brk!r}")
        brk_rank, brk_part = int(fields[0]), fields[1]
        brk_mode = fields[2] if len(fields) == 3 else ""
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    os.environ.setdefault("CCL_WORKER_COUNT", "1")
    os.environ.setdefault("CCL_WORKER_AFFINITY", ",".join(str(cores[i % len(cores)]) for i in range(local_world)))

    import torch
    import torch.distributed as dist

    xpu = getattr(torch, "xpu", None)
    intel = xpu is not None and xpu.is_available()
    backend = args.backend if args.backend != "auto" else ("xccl" if intel else "gloo")
    if backend == "xccl":
        xpu.set_device(local)
        dev = torch.device("xpu")
    else:
        dev = torch.device("cpu")

    def wait_for_card() -> None:
        if dev.type == "xpu":
            xpu.synchronize()

    def say(msg: str, everyone: bool = False) -> None:
        if everyone or rank == 0:
            print(f"[check {rank}/{world}] {msg}", flush=True)

    dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=args.timeout))
    host = os.uname().nodename.split(".")[0]
    say(f"{world} processes, backend {backend}, device {dev.type}, torch {torch.__version__}, first process on {host}, "
        f"transport {os.environ.get('FI_PROVIDER', 'the default')}")

    # The pattern itself, computed on the card, against the same arithmetic on the CPU: an error of
    # the card's arithmetic must not pass for an error of the exchange.
    probe = pattern(torch, 0, 4096, rank, dev).cpu()
    if not bool((probe == pattern(torch, 0, 4096, rank, torch.device("cpu"))).all()):
        say("FAILED: the card computes the test pattern differently from the CPU", everyone=True)
        return 1

    def corrupt(buf) -> None:
        if rank != brk_rank:
            return
        n = buf.numel()
        k = max(1, n // 1000)
        s = {"head": 0, "middle": n // 2, "tail": n - k}[brk_part]
        buf[s:s + k] += 1.0

    all_ok = True

    def report(what: str, res: dict) -> bool:
        """Say what one exchange came to: every process that saw a wrong value, and the first process for all."""
        now, waited, later = res["readings"]
        if any_wrong(res["readings"]):
            say(f"FAILED {what}: read at once: {describe(now)}; after waiting for the card: {describe(waited)}; "
                f"{args.settle:g} s later: {describe(later)}", everyone=True)
        if rank == 0:
            state = "every value right on every process" if not res["failed"] else f"WRONG on {res['failed']} of {world} processes"
            say(f"{what}: {state} (the call returned after {res['secs']:.2f} s)")
        return res["failed"] == 0

    for n in sizes:
        mb = n * 4 / 2 ** 20
        big = [torch.empty(n, dtype=torch.float32, device=dev)]
        for rep in range(args.repeats):
            res = one_exchange(torch, dist, dev, rank, world, n, settle=args.settle, chunk=args.chunk, wait=wait_for_card, bufs=big,
                               tamper=(lambda bufs: corrupt(bufs[0])) if brk_mode in ("", "one") else None)
            all_ok = report(f"one piece of {n:,} values ({mb:,.1f} MB), pass {rep + 1}", res) and all_ok
        del big

    if args.pieces_mb > 0 and sizes:
        n = sizes[0]
        per = max(1, int(args.pieces_mb * 2 ** 20) // 4)
        bufs = [torch.empty(e - s, dtype=torch.float32, device=dev) for s, e in cuts(n, per)]
        hit = {"head": 0, "middle": len(bufs) // 2, "tail": len(bufs) - 1}
        for rep in range(args.repeats):
            res = one_exchange(torch, dist, dev, rank, world, n, per=per, settle=args.settle, chunk=args.chunk, wait=wait_for_card, bufs=bufs,
                               tamper=(lambda bs: corrupt(bs[hit[brk_part]])) if brk_rank is not None and brk_mode in ("", "pieces") else None)
            all_ok = report(f"{len(bufs)} pieces of {args.pieces_mb:g} MB ({n:,} values), pass {rep + 1}", res) and all_ok
        del bufs

    dist.barrier()
    say("RESULT: " + ("every value of every exchange was right" if all_ok else "AT LEAST ONE EXCHANGE WAS WRONG"))
    dist.destroy_process_group()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
