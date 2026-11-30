"""Carve a held-out validation set out of a shard build WITHOUT copying data: symlink the validation
shards into a val dir and the rest into a train dir, each with its own meta.json, so validation loss
is measured on tokens the model never trains on.

  python scripts/holdout_shard.py --shards data/shards --train data/shards_train --val data/shards_val_ultra
  python scripts/holdout_shard.py --shards data/shards --train ... --val ... --val-first --from-progress

--val-first holds out the FIRST shard(s) instead of the last. Use it for a run that must start before
the build has finished: the first shard exists from the start, so the validation set is the same at
every point of the run, and the training set only ever grows at its end.
--from-progress accepts a build that is still running and takes the shards it has COMPLETED so far
(its progress.json). Run the same command again later to pick up the new shards.

Running it again on existing folders is allowed only if nothing the trainer has already read moves:
the old training list must be the beginning of the new one and the validation list must be unchanged.
Anything else would make a resumed run read different tokens at its saved position, so it is refused.
"""
import argparse
import json
import os


def load_index(shards_dir: str, from_progress: bool = False) -> dict:
    """meta.json of a finished build, or (with from_progress) the completed shards of a running one."""
    meta_path = os.path.join(shards_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    prog_path = os.path.join(shards_dir, "progress.json")
    if not from_progress:
        raise FileNotFoundError(f"{meta_path} does not exist: the build has not finished. To start on the shards it has "
                                f"completed so far, pass --from-progress (with --val-first).")
    if not os.path.exists(prog_path):
        raise FileNotFoundError(f"neither meta.json nor progress.json in {shards_dir}: no shard has been completed yet")
    with open(prog_path, encoding="utf-8") as f:
        prog = json.load(f)
    return {"dtype": "uint16", "shards": prog["shards"], "partial": True}


def split(names: list, n_val: int, val_first: bool) -> tuple[list, list]:
    """(train names, val names), each in build order."""
    assert len(names) > n_val >= 1, "need more shards than the held-out count"
    return (names[n_val:], names[:n_val]) if val_first else (names[:-n_val], names[-n_val:])


def check_stable(dst: str, rows: list, role: str) -> None:
    """Refuse a re-run that would move tokens a trainer may already have read."""
    old_path = os.path.join(dst, "meta.json")
    if not os.path.exists(old_path):
        return
    with open(old_path, encoding="utf-8") as f:
        old = [(s["name"], int(s["tokens"])) for s in json.load(f)["shards"]]
    new = [(r["name"], int(r["tokens"])) for r in rows]
    if role == "val" and old != new:
        raise ValueError(f"{dst} already holds a different validation set ({[n for n, _ in old]} then, {[n for n, _ in new]} "
                         f"now). The validation set must never change during a run.")
    if role == "train" and new[:len(old)] != old:
        raise ValueError(f"{dst} already lists shards that are not the beginning of the new list. A resumed run would read "
                         f"different tokens at its saved position. Use the same --val-first / --n-val as before.")


def link_set(src: str, meta: dict, names: list, dst: str, role: str) -> dict:
    by_name = {s["name"]: s for s in meta["shards"]}
    rows = [{"name": n, "tokens": int(by_name[n]["tokens"])} for n in names]
    check_stable(dst, rows, role)
    os.makedirs(dst, exist_ok=True)
    for r in rows:
        link = os.path.join(dst, r["name"])
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(src, r["name"])), link)
    out = {k: v for k, v in meta.items() if k not in ("shards", "total_tokens", "by_source", "rows_by_source")}
    out["shards"] = rows
    out["total_tokens"] = sum(r["tokens"] for r in rows)
    tmp = os.path.join(dst, "meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, os.path.join(dst, "meta.json"))
    return out


def holdout(shards: str, train: str, val: str, n_val: int = 1, val_first: bool = False, from_progress: bool = False):
    meta = load_index(shards, from_progress)
    if meta.get("partial") and not val_first:
        raise ValueError("a build that is still running can only be split with --val-first: its last shard changes as it grows")
    tr_names, va_names = split([s["name"] for s in meta["shards"]], n_val, val_first)
    va = link_set(shards, meta, va_names, val, "val")
    tr = link_set(shards, meta, tr_names, train, "train")
    return tr, va


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="data/shards")
    ap.add_argument("--train", default="data/shards_train")
    ap.add_argument("--val", default="data/shards_val_ultra")
    ap.add_argument("--n-val", type=int, default=1)
    ap.add_argument("--val-first", action="store_true", help="hold out the first shard(s), not the last")
    ap.add_argument("--from-progress", action="store_true", help="accept a build that is still running")
    args = ap.parse_args()
    tr, va = holdout(args.shards, args.train, args.val, args.n_val, args.val_first, args.from_progress)
    note = "  (the build is still running: run this again to add its new shards)" if tr.get("partial") else ""
    print(f"train: {len(tr['shards'])} shards, {tr['total_tokens']:,} tokens -> {args.train}{note}")
    print(f"val:   {len(va['shards'])} shards, {va['total_tokens']:,} tokens -> {args.val}")


if __name__ == "__main__":
    main()
