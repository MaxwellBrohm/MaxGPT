"""Check a job's GPUs before it asks a working trainer to hand a run over.

slurm/pretrain_chain.sbatch runs the command in MAXGPT_PREFLIGHT before a newcomer asks the job
that is training to stop; this is that command. Every card the job can see must answer, have
room for the model, and get a small computation right. One line per card; exit code 1 at the
first card that fails, 0 when all pass. NVIDIA cards (cuda) and Intel GPUs (xpu) alike.

A card can also hang: on 4 Dec 2026 the first operation on one card of a node never returned,
for any process, while the node's other cards answered in half a second. So the whole check has
a time limit (--timeout, 120 seconds), after which it fails and names the card it was waiting for.

And a card can be gone: the same day a node showed seven of its eight cards to every job after
one of them was lost, and the seven were healthy. So the cards a job can see are counted against
the cards it was given (--expect, by default from the job's environment).

    python scripts/gpu_preflight.py --min-free-gb 60
"""
import argparse
import faulthandler
import math
import os
import sys
import threading
import time


def start_watchdog(seconds: float, progress: dict, say=print, leave=os._exit, backstop: bool = True):
    """Fail the check when it has not finished after `seconds`: say which card was being waited
    for (progress["card"], set by check) and leave with exit code 1. The message comes from a
    timer thread; should that thread never get to run (a card that hangs inside a call that keeps
    the interpreter's lock), faulthandler ends the process a little later with the same exit code.
    Returns a function that calls the watchdog off."""
    if seconds <= 0:
        return lambda: None

    def fire() -> None:
        card = progress.get("card")
        where = "the cards were still being counted" if card is None else f"card {card} did not answer"
        say(f"[preflight] FAILED: no result after {seconds:g} s ({where})")
        leave(1)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    if backstop:
        faulthandler.dump_traceback_later(seconds + min(15.0, seconds), exit=True)

    def stop() -> None:
        timer.cancel()
        if backstop:
            faulthandler.cancel_dump_traceback_later()
    return stop


def expected_cards(kind: str, environ=None) -> int:
    """How many cards this job was given, 0 when that cannot be told. The job's own list of cards
    counts first (ZE_AFFINITY_MASK for Intel GPUs, where 0.0 and 0.1 are two halves of card 0;
    CUDA_VISIBLE_DEVICES for NVIDIA): whoever narrows it to look at one card means one card.
    Otherwise the number Slurm gave the job on this node."""
    env = os.environ if environ is None else environ
    intel = kind == "xpu"
    listed = env.get("ZE_AFFINITY_MASK" if intel else "CUDA_VISIBLE_DEVICES")
    if listed is not None:
        cards = {(c.strip().split(".")[0] if intel else c.strip()) for c in str(listed).split(",")}
        cards -= {"", "-1", "NoDevFiles"}
        if cards:
            return len(cards)
    n = str(env.get("SLURM_GPUS_ON_NODE", "")).strip()
    return int(n) if n.isdigit() else 0


def check(cuda, make_work, min_free_gb: float, say=print, progress=None, expect: int = 0) -> int:
    """`cuda` is torch.cuda, torch.xpu or a stand-in; `make_work(i)` runs a small computation on
    card i and returns a number; `progress["card"]` is kept at the card being checked; `expect` is
    the number of cards the job was given (0: not known, nothing to compare). Returns the exit
    code."""
    if not cuda.is_available():
        say("[preflight] no GPU is visible to this job")
        return 1
    n = cuda.device_count()
    if n < 1:
        say("[preflight] no GPU is visible to this job")
        return 1
    if expect and n < expect:
        say(f"[preflight] FAILED: this job was given {expect} cards and only {n} can be seen: "
            f"a card of this node is not usable")
        return 1
    for i in range(n):
        if progress is not None:
            progress["card"] = i
        t0 = time.time()
        try:
            free, total = cuda.mem_get_info(i)
            name = cuda.get_device_name(i)
            value = make_work(i)
        except Exception as e:
            say(f"[preflight] card {i} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
            return 1
        free_gb, total_gb = free / 2**30, total / 2**30
        if not math.isfinite(value):
            say(f"[preflight] card {i} ({name}) FAILED: a matrix product came back as {value}")
            return 1
        if free_gb < min_free_gb:
            say(f"[preflight] card {i} ({name}) FAILED: {free_gb:.1f} of {total_gb:.1f} GB free, "
                f"{min_free_gb:g} needed (something else is using the card)")
            return 1
        say(f"[preflight] card {i} ({name}): {free_gb:.1f} of {total_gb:.1f} GB free, computation ok "
            f"({time.time() - t0:.1f} s)")
    say(f"[preflight] {n} card(s) ready")
    return 0


def pick_backend(torch):
    """("cuda", torch.cuda) where NVIDIA cards are visible, ("xpu", torch.xpu) where Intel GPUs are,
    and cuda otherwise (which then reports that no GPU is visible)."""
    xpu = getattr(torch, "xpu", None)
    if not torch.cuda.is_available() and xpu is not None and xpu.is_available():
        return "xpu", xpu
    return "cuda", torch.cuda


def run(torch, min_free_gb: float, timeout: float, expect=None) -> int:
    """The check on this machine's cards, with its time limit. `expect` is the number of cards the
    job was given; None reads it from the job's environment. Returns the exit code."""
    def say(s: str) -> None:
        print(s, flush=True)

    progress = {"card": None}
    stop = start_watchdog(timeout, progress, say=say)
    try:
        kind, mod = pick_backend(torch)

        def work(i: int) -> float:
            x = torch.randn(2048, 2048, device=f"{kind}:{i}")
            y = (x @ x.t()).float().diagonal().sum().item()      # a sum of squares: positive and finite on a healthy card
            return y if y > 0 else float("nan")

        want = expected_cards(kind) if expect is None else expect
        return check(mod, work, min_free_gb, say=say, progress=progress, expect=want)
    finally:
        stop()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="free memory every card must have")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="seconds the whole check may take before it fails (0: no limit)")
    ap.add_argument("--expect", type=int, default=None,
                    help="cards this job was given: fewer visible is a failure "
                         "(default: from the job's environment; 0: do not compare)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch
    except Exception as e:
        print(f"[preflight] cannot import torch: {type(e).__name__}: {e}", flush=True)
        return 1
    return run(torch, args.min_free_gb, args.timeout, args.expect)


if __name__ == "__main__":
    sys.exit(main())
