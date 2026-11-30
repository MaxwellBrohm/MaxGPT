"""Start a side run from a kept checkpoint of the main run, without touching the main run.

    python scripts/branch_run.py --from runs/pretrain/checkpoints/milestone_00019072.pt \
        --to runs/demo --config configs/ultra_h100_demo25.yaml

Why: under warmup-stable-decay the main run sits at its peak learning rate until 80% of its tokens.
A checkpoint from that stretch is a model that has not been annealed. The model to show is a COPY of
it, given its own short decay (and then chat fine-tuning) in a separate run folder. The main run later
continues from the original file, which this script never opens for writing.

What it does:
  1. checks that the branch config's decay starts exactly at the checkpoint's step, with the same
     tokens per step and the same model, and refuses otherwise (a mismatch would silently give a
     different learning-rate path, which is the one thing a branch must not do);
  2. records the source file's SHA-256 beside it (<file>.sha256) the first time, and on every later
     call proves the file is still byte-identical; marks the source read-only;
  3. makes a real copy (never a hard link) as <to>/checkpoints/ckpt_<step>.pt with latest.json, and
     copies metrics.jsonl so the loss curve and the gradient watch carry on;
  4. writes <to>/BRANCH.json: where it came from, the hash, the schedule it will follow.
Then train the branch with the usual job script: MAXGPT_RUN=<to> MAXGPT_CONFIG=<config>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/


def sha256_file(path: str, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def schedule_of(tcfg: dict, seq_len: int) -> dict:
    """The step counts the trainer derives from a train config (same arithmetic as train/trainer.py)."""
    tps = int(tcfg["micro_batch"]) * int(tcfg["grad_accum"]) * int(seq_len)
    total = max(1, int(float(tcfg["total_tokens"]) // tps))
    frac = float(tcfg.get("decay_frac", 0.15))
    return {"tokens_per_step": tps, "total_steps": total, "decay_start_step": int(total * (1.0 - frac)),
            "decay_frac": frac, "decay_shape": str(tcfg.get("decay_shape", "cosine"))}


def check_branch(ck_step: int, ck_model_cfg: dict, ck_train_cfg: dict, model_cfg: dict, train_cfg: dict) -> dict:
    """Raise ValueError unless a run under (model_cfg, train_cfg) continues the checkpoint exactly and
    begins its decay at the checkpoint's step. Returns the branch schedule."""
    seq = int(model_cfg["seq_len"])
    new = schedule_of(train_cfg, seq)
    old = schedule_of(ck_train_cfg, int(ck_model_cfg.get("seq_len", seq)))
    if new["tokens_per_step"] != old["tokens_per_step"]:
        raise ValueError(f"tokens per step differ: the checkpoint's run used {old['tokens_per_step']:,}, the branch config "
                         f"gives {new['tokens_per_step']:,}. The schedule counts steps, so they must match.")
    diff = sorted(k for k in set(model_cfg) | set(ck_model_cfg)
                  if k in model_cfg and k in ck_model_cfg and _norm(model_cfg[k]) != _norm(ck_model_cfg[k]))
    if diff:
        raise ValueError(f"the branch config describes a different model than the checkpoint: {diff}")
    if ck_step > old["decay_start_step"]:
        raise ValueError(f"the checkpoint (step {ck_step:,}) is already inside the main run's decay "
                         f"(from step {old['decay_start_step']:,}); branch from an earlier one")
    if new["decay_start_step"] != ck_step:
        want = [f"total_tokens {(int(round(ck_step / (1.0 - f))) + 1) * new['tokens_per_step']:.4g} with decay_frac {f}"
                for f in (0.2, 0.25, 0.1)]
        raise ValueError(f"the branch config starts its decay at step {new['decay_start_step']:,}, but the checkpoint is at "
                         f"step {ck_step:,}. They must be equal. Candidates to try: " + "; ".join(want))
    for key in ("lr", "warmup_tokens", "optimizer", "weight_decay", "embed_weight_decay", "cautious_wd", "betas", "z_loss",
                "grad_clip"):
        if _norm(train_cfg.get(key)) != _norm(ck_train_cfg.get(key)):
            raise ValueError(f"train.{key} differs from the checkpoint's run ({ck_train_cfg.get(key)!r} -> {train_cfg.get(key)!r}): "
                             f"a branch changes only the length of the run and its decay")
    return new


def _norm(v):
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def seal(path: str) -> str:
    """Record (first call) or verify (later calls) the file's SHA-256 in <path>.sha256, and mark the
    file read-only. Returns the hash. Raises RuntimeError if the file changed since it was recorded."""
    side = path + ".sha256"
    now = sha256_file(path)
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            was = f.read().split()[0]
        if was != now:
            raise RuntimeError(f"{path} has CHANGED since its hash was recorded ({was[:12]} then, {now[:12]} now). "
                               f"Do not branch from it or resume from it until this is understood.")
    else:
        with open(side, "w", encoding="utf-8") as f:
            f.write(f"{now}  {os.path.basename(path)}\n")
    mode = os.stat(path).st_mode
    os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return now


def branch(src: str, dst_run: str, model_cfg: dict, train_cfg: dict, config_path: str = "") -> dict:
    import torch
    src = os.path.abspath(src)
    dst_run = os.path.abspath(dst_run)
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    src_run = os.path.dirname(os.path.dirname(src))
    if dst_run == src_run or dst_run.startswith(src_run + os.sep):
        raise ValueError(f"the branch must live outside the run it comes from ({src_run})")
    ck_dir = os.path.join(dst_run, "checkpoints")
    if os.path.exists(os.path.join(ck_dir, "latest.json")):
        raise FileExistsError(f"{dst_run} already holds a run; choose a new folder or remove it yourself")
    ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    step = int(ck["step"])
    sched = check_branch(step, dict(ck["model_cfg"]), dict(ck["train_cfg"]), model_cfg, train_cfg)
    del ck
    digest = seal(src)
    os.makedirs(ck_dir, exist_ok=True)
    name = f"ckpt_{step:08d}.pt"
    tmp = os.path.join(ck_dir, name + ".tmp")
    shutil.copyfile(src, tmp)                           # a real copy: the branch must never share an inode with the source
    os.chmod(tmp, 0o644)
    if sha256_file(tmp) != digest:
        os.remove(tmp)
        raise RuntimeError("the copy does not match the source; nothing was written. Check the disk and try again.")
    os.replace(tmp, os.path.join(ck_dir, name))
    with open(os.path.join(ck_dir, "latest.json"), "w", encoding="utf-8") as f:
        json.dump({"path": name, "step": step}, f)
    metrics = os.path.join(src_run, "metrics.jsonl")
    if os.path.exists(metrics):                         # the history up to the branch point, and nothing after it
        with open(metrics, encoding="utf-8") as fin, open(os.path.join(dst_run, "metrics.jsonl"), "w", encoding="utf-8") as fout:
            for line in fin:
                try:
                    row_step = json.loads(line).get("step")
                except ValueError:
                    continue
                if row_step is None or int(row_step) <= step:
                    fout.write(line)
    info = {"source": src, "source_sha256": digest, "source_step": step, "config": config_path,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), **sched,
            "decay_steps": sched["total_steps"] - sched["decay_start_step"],
            "tokens_at_branch": step * sched["tokens_per_step"],
            "tokens_at_end": sched["total_steps"] * sched["tokens_per_step"]}
    with open(os.path.join(dst_run, "BRANCH.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="a kept checkpoint of the main run (milestone_*.pt)")
    ap.add_argument("--to", required=True, help="the branch's own run folder (must not exist as a run)")
    ap.add_argument("--config", required=True, help="the branch config: same model and recipe, its own total_tokens / decay")
    ap.add_argument("--verify-only", action="store_true", help="only check that the source still matches its recorded hash")
    args = ap.parse_args()
    if args.verify_only:
        print(f"[branch] {args.src} matches its recorded hash {seal(args.src)[:16]}...")
        return
    from model import load_yaml
    raw = load_yaml(args.config)
    info = branch(args.src, args.to, dict(raw["model"]), dict(raw["train"]), args.config)
    print(f"[branch] {info['source']} (step {info['source_step']:,}, {info['tokens_at_branch'] / 1e9:.2f}B tokens, "
          f"sha256 {info['source_sha256'][:16]}...) copied to {args.to}")
    print(f"[branch] the branch decays ({info['decay_shape']}) over {info['decay_steps']:,} steps to step "
          f"{info['total_steps']:,} ({info['tokens_at_end'] / 1e9:.2f}B tokens). The source is sealed read-only.")
    print(f"[branch] next: MAXGPT_RUN={args.to} MAXGPT_CONFIG={args.config} with the usual job script")


if __name__ == "__main__":
    main()
