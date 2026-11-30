"""Held-out loss of one or more checkpoints on the same fixed slice of a shard folder.

    python scripts/eval_loss.py --config configs/ultra_h100.yaml --data data/shards_val_ultra \
        runs/demo_merge/merged_*.pt runs/pretrain/checkpoints/milestone_00019072.pt

Prints one line per file, best first: the way to choose between merged models, a decayed branch and
the raw checkpoint before spending fine-tuning time on one. Accepts full checkpoints and weights files.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/


def score(config: str, data_dir: str, paths: list, device: str, batches: int = 40, batch_size: int = 8) -> list:
    """[(loss, path), ...] sorted best first. Every file sees the same batches."""
    import torch
    from data import PackedShardDataset
    from eval.harness import eval_perplexity
    from model import ModelConfig, MaxGPTUltra
    from scripts.eval_suite import load_weights
    mcfg = ModelConfig.from_yaml(config)
    out = []
    for p in paths:
        model = MaxGPTUltra(mcfg)
        load_weights(model, p)
        model.to(device)
        data = PackedShardDataset(data_dir, mcfg.seq_len)
        with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            rec = eval_perplexity(model, data, n_batches=batches, batch_size=batch_size, device=device)
        out.append((float(rec["val_loss"]), p))
        del model
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="held-out shard folder (data/shards_val_ultra)")
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("checkpoints", nargs="+")
    args = ap.parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = score(args.config, args.data, args.checkpoints, device, args.batches, args.batch_size)
    for loss, p in rows:
        print(f"{loss:.4f}  {p}")
    print(f"best: {rows[0][1]}")


if __name__ == "__main__":
    main()
