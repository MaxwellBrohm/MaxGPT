"""Check a job's GPUs before it asks a working trainer to hand a run over.

slurm/pretrain_chain.sbatch runs the command in MAXGPT_PREFLIGHT before a newcomer asks the job
that is training to stop; this is that command. Every card the job can see must answer, have
room for the model, and get a small computation right. One line per card; exit code 1 at the
first card that fails, 0 when all pass. NVIDIA cards (cuda) and Intel GPUs (xpu) alike.

    python scripts/gpu_preflight.py --min-free-gb 60
"""
import argparse
import math
import sys
import time


def check(cuda, make_work, min_free_gb: float, say=print) -> int:
    """`cuda` is torch.cuda, torch.xpu or a stand-in; `make_work(i)` runs a small computation on
    card i and returns a number. Returns the exit code."""
    if not cuda.is_available():
        say("[preflight] no GPU is visible to this job")
        return 1
    n = cuda.device_count()
    if n < 1:
        say("[preflight] no GPU is visible to this job")
        return 1
    for i in range(n):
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="free memory every card must have")
    args = ap.parse_args()
    try:
        import torch
    except Exception as e:
        print(f"[preflight] cannot import torch: {type(e).__name__}: {e}", flush=True)
        return 1

    kind, mod = pick_backend(torch)

    def work(i: int) -> float:
        x = torch.randn(2048, 2048, device=f"{kind}:{i}")
        y = (x @ x.t()).float().diagonal().sum().item()      # a sum of squares: positive and finite on a healthy card
        return y if y > 0 else float("nan")

    return check(mod, work, args.min_free_gb, say=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
