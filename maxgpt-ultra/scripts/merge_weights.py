"""Average the last weights-only snapshots of a run into one model.

    python scripts/merge_weights.py --run runs/pretrain --upto 19072 --window-steps 3814 --out runs/demo/merged_4B.pt
    python scripts/merge_weights.py --run runs/pretrain --upto 19072 --window-steps 954,1907,3814 --out-dir runs/demo

Why: until 80% of its tokens the main run trains at its peak learning rate, so any single checkpoint
from that stretch is a noisy model. Averaging the snapshots of the last few billion tokens removes
most of that noise without any training, in minutes. Published results (WSM, arXiv 2507.17634; PMA,
arXiv 2505.12082): a uniform mean over a window acts like a linear decay over that window, the window
length matters most, 4 or more snapshots are enough, and a merged model is a good start for chat
fine-tuning. It does not reach the loss of a real decay, so compare it with the decay branch on
held-out loss and use the better one. Nothing here writes into the run it reads.

--scheme uniform (default) or 1-sqrt (the oldest snapshot weighs most, the weights of a 1 - sqrt decay).
The output is a weights file ({"model", "step", ...}) that eval_suite.py and sft.py --init accept.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/


def snapshots(run: str) -> list[tuple[int, str]]:
    """(step, path) of every weights-only snapshot of a run, oldest first."""
    out = []
    for p in glob.glob(os.path.join(run, "checkpoints", "weights_*.pt")):
        m = re.search(r"weights_(\d+)\.pt$", p)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def pick(snaps: list[tuple[int, str]], upto: int, window_steps: int) -> list[tuple[int, str]]:
    """The snapshots in (upto - window_steps, upto], oldest first."""
    return [(s, p) for s, p in snaps if upto - window_steps < s <= upto]


def merge_weights_for(n: int, scheme: str = "uniform") -> list[float]:
    """Weights for n snapshots, oldest first, summing to 1."""
    if n < 1:
        raise ValueError("nothing to merge")
    if scheme == "uniform":
        return [1.0 / n] * n
    if scheme == "1-sqrt":                     # c_j = w_j - w_(j+1) for the schedule w = 1 - sqrt(t)
        return [math.sqrt((j + 1) / n) - math.sqrt(j / n) for j in range(n)]
    raise ValueError(f"unknown scheme {scheme!r}: uniform | 1-sqrt")


def merge(paths: list[str], weights: list[float]) -> dict:
    """The weighted mean of the snapshots' float tensors (accumulated in float64, returned in each
    tensor's own dtype). Anything that is not a float tensor is taken from the newest snapshot."""
    import torch
    assert len(paths) == len(weights) and paths and abs(sum(weights) - 1.0) < 1e-9
    acc: dict = {}
    newest = None
    for path, w in zip(paths, weights):
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        if newest is not None and set(sd) != set(newest):
            raise ValueError(f"{path} holds different tensors than the others: not snapshots of one model")
        for k, v in sd.items():
            if torch.is_floating_point(v):
                acc[k] = acc[k] + v.double() * w if k in acc else v.double() * w
        newest = sd
    return {k: (acc[k].to(v.dtype) if k in acc else v) for k, v in newest.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the run whose checkpoints/weights_*.pt to average (read only)")
    ap.add_argument("--upto", type=int, required=True, help="the newest step to include (the branch point)")
    ap.add_argument("--window-steps", required=True, help="how far back to reach, in steps; a comma list makes one merge each")
    ap.add_argument("--scheme", default="uniform")
    ap.add_argument("--min-count", type=int, default=4, help="refuse a merge of fewer snapshots than this")
    ap.add_argument("--out", default=None, help="output file (one window)")
    ap.add_argument("--out-dir", default=None, help="output folder (several windows): merged_<steps>.pt each")
    args = ap.parse_args()
    import torch
    windows = [int(float(w)) for w in str(args.window_steps).split(",")]
    if (args.out is None) == (args.out_dir is None) or (args.out and len(windows) != 1):
        sys.exit("[merge] give --out for one window, or --out-dir for several")
    run = os.path.abspath(args.run)
    snaps = snapshots(run)
    if not snaps:
        sys.exit(f"[merge] no weights_*.pt under {run}/checkpoints (is train.weights_every set?)")
    for w in windows:
        chosen = pick(snaps, args.upto, w)
        if len(chosen) < args.min_count:
            sys.exit(f"[merge] only {len(chosen)} snapshot(s) in the last {w:,} steps up to {args.upto:,} "
                     f"(steps on disk: {[s for s, _ in snaps]}); need {args.min_count}")
        out = args.out or os.path.join(args.out_dir, f"merged_{w:08d}.pt")
        out = os.path.abspath(out)
        if out.startswith(run + os.sep):
            sys.exit("[merge] write the result outside the run it was read from")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        weights = merge_weights_for(len(chosen), args.scheme)
        model = merge([p for _, p in chosen], weights)
        tmp = out + ".tmp"
        torch.save({"model": model, "step": int(args.upto), "merged_from": [s for s, _ in chosen],
                    "merge_weights": weights, "scheme": args.scheme, "window_steps": w}, tmp)
        os.replace(tmp, out)
        print(f"[merge] {len(chosen)} snapshots, steps {chosen[0][0]:,} to {chosen[-1][0]:,} ({args.scheme}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
