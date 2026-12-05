"""Atomic, resumable checkpointing.

A checkpoint captures everything needed for exact continuation: model weights, optimizer
state (Adam moments), step, the data-loader position, the configs, the seed, and RNG
state. Writes are atomic (temp file + os.replace) so a crash or power loss mid-save can
never corrupt a checkpoint. We keep the last K plus an optional best, and a `latest.json`
pointer for resume-from-latest.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import torch


def _atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)   # atomic on the same filesystem


def _atomic_save_json(obj, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class CheckpointManager:
    def __init__(self, out_dir: str, keep_last: int = 3):
        self.dir = out_dir
        self.keep_last = keep_last
        os.makedirs(out_dir, exist_ok=True)

    def save(self, *, model, optimizer, step: int, data_state: dict, model_cfg: dict,
             train_cfg: dict, seed: int, best: bool = False, metrics: dict | None = None,
             extra: dict | None = None) -> str:
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "data_state": data_state,
            "model_cfg": model_cfg,
            "train_cfg": train_cfg,
            "seed": seed,
            "rng_torch": torch.get_rng_state(),
            "metrics": metrics or {},
            "extra": extra or {},        # e.g. the fp16 loss-scaler state
        }
        if torch.cuda.is_available():
            payload["rng_cuda"] = torch.cuda.get_rng_state_all()
        path = os.path.join(self.dir, f"ckpt_{step:08d}.pt")
        _atomic_save(payload, path)
        _atomic_save_json({"path": os.path.basename(path), "step": step},
                          os.path.join(self.dir, "latest.json"))
        if best:
            _atomic_save(payload, os.path.join(self.dir, "best.pt"))
        self._prune()
        return path

    def _prune(self) -> None:
        cks = sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))
        for p in cks[:-self.keep_last] if self.keep_last > 0 else []:
            try:
                os.remove(p)
            except OSError:
                pass

    def save_weights(self, model, step: int, keep: int = 12, before_prune=None) -> str:
        """A weights-only snapshot (fp32 state_dict, ~4 bytes/param, no optimizer state) kept in its
        own series `weights_XXXXXXXX.pt` with its own retention. Used through the decay phase so
        the end-of-run checkpoint averaging has candidates without keeping 15GB full checkpoints.
        `before_prune`, if given, is called once the new file is in place and before any older one
        is removed: the moment at which every snapshot of the series still exists."""
        path = os.path.join(self.dir, f"weights_{step:08d}.pt")
        _atomic_save({"model": model.state_dict(), "step": step}, path)
        if before_prune is not None:
            before_prune()
        for p in sorted(glob.glob(os.path.join(self.dir, "weights_*.pt")))[:-keep] if keep > 0 else []:
            try:
                os.remove(p)
            except OSError:
                pass
        return path

    def keep_weights(self, name: str) -> int:
        """Set the weights-only snapshots that exist right now aside in <run>/kept/<name>/checkpoints/,
        where pruning never looks: hard links where the filesystem allows them (no extra space until
        the originals are pruned), copies otherwise. Returns how many are there afterwards.
        `scripts/merge_weights.py --run <run>/kept/<name>` reads that folder like a run's own."""
        dst_dir = os.path.join(os.path.dirname(os.path.abspath(self.dir)), "kept", name, "checkpoints")
        os.makedirs(dst_dir, exist_ok=True)
        for src in sorted(glob.glob(os.path.join(self.dir, "weights_*.pt"))):
            dst = os.path.join(dst_dir, os.path.basename(src))
            if os.path.exists(dst):
                continue
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        return len(glob.glob(os.path.join(dst_dir, "weights_*.pt")))

    def archive_dir(self) -> str:
        """<run>_archive/checkpoints: a folder BESIDE the run and laid out like one, where no pruning looks."""
        return os.path.join(os.path.dirname(os.path.abspath(self.dir)) + "_archive", "checkpoints")

    def archive_weights(self) -> tuple[int, int]:
        """Give every weights-only snapshot that exists right now a second name in archive_dir(): a hard
        link where the filesystem allows it (no extra space until the run prunes its own name for the
        file), a copy otherwise, written under a temporary name first so that a file with a snapshot's
        name is always a whole one. Returns (snapshots in the archive, how many of them are new).
        `scripts/merge_weights.py --run <run>_archive` reads the folder like a run's own."""
        dst_dir = self.archive_dir()
        os.makedirs(dst_dir, exist_ok=True)
        new = 0
        for src in sorted(glob.glob(os.path.join(self.dir, "weights_*.pt"))):
            dst = os.path.join(dst_dir, os.path.basename(src))
            if os.path.exists(dst):
                continue
            try:
                os.link(src, dst)
            except FileExistsError:                 # someone else gave it the name in the meantime
                continue
            except OSError:
                shutil.copy2(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
            new += 1
        return len(glob.glob(os.path.join(dst_dir, "weights_*.pt"))), new

    def keep_copy(self, name: str) -> str | None:
        """A permanent copy of the latest full checkpoint as <name>.pt, which pruning never touches
        (milestones for rolling far back, and the branch point at the start of the LR decay). A hard
        link where the filesystem allows it, so it costs no extra space until the original is pruned."""
        src = self.latest_path()
        if not src:
            return None
        dst = os.path.join(self.dir, f"{name}.pt")
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        return dst

    def latest_path(self) -> str | None:
        p = os.path.join(self.dir, "latest.json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            name = json.load(f)["path"]
        full = os.path.join(self.dir, name)
        return full if os.path.exists(full) else None


def load_checkpoint(path: str, model, optimizer=None, map_location: str = "cpu") -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ck["model"])
    if optimizer is not None and ck.get("optimizer"):
        optimizer.load_state_dict(ck["optimizer"])
    return ck
