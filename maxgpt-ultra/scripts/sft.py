"""Supervised fine-tuning: turn the pretrained base model into a chat assistant.

  python scripts/sft.py --config configs/ultra.yaml --init runs/ultra/checkpoints/best.pt \
      --tokenizer tokenizer/maxgpt-ultra.tokenizer.json --data data/sft.jsonl --out runs/sft

Loads the pretrained weights, then fine-tunes on chat data with assistant-only loss
masking (reusing the same trainer, just a lower LR and a short schedule). Auto-resumes
from --out, and supports the GUI stop-file for pause/play.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/
from cfg import configure_triton_ptxas, cuda_alloc_conf
cuda_alloc_conf()            # expandable-segments allocator where the driver handles it (less VRAM fragmentation)
configure_triton_ptxas()   # old driver + CUDA 11.8 ptxas -> torch.compile still works (Lambda box)

import torch

from model import ModelConfig, MaxGPTUltra
from tokenizer.tokenizer import UltraTokenizer
from posttrain.sft_data import SFTDataset, ReplayBlend, load_chat_jsonl, shuffled, data_order
from data.loader import PackedShardDataset
from model import load_yaml
from train.trainer import Trainer
from train.checkpoint import load_checkpoint
from train import dist as D


def sft_train_config(args, micro_batch: int, grad_accum: int, total_tokens: int, optimizer: str, pretrain_cfg: dict) -> dict:
    """The trainer settings for a fine-tuning run. The schedule is warmup, constant, decay to zero;
    its three knobs come from the command line because the right ones depend on the base model."""
    if not 0.0 <= args.warmup_frac < 1.0 or not 0.0 < args.decay_frac <= 1.0 or args.warmup_frac + args.decay_frac > 1.0:
        raise ValueError(f"warmup {args.warmup_frac} and decay {args.decay_frac} must be fractions that fit in one run")
    cfg = {"micro_batch": micro_batch, "grad_accum": grad_accum,
           "total_tokens": total_tokens, "warmup_tokens": int(args.warmup_frac * total_tokens),
           "lr": args.lr, "decay_frac": args.decay_frac, "decay_shape": args.decay_shape, "z_loss": 0.0, "grad_clip": 1.0,
           "autosave_minutes": 15, "log_every": 10, "keep_last_k": 2,
           "grad_checkpointing": False, "optimizer_8bit": False, "milestone_tokens": 0, "keep_decay_start": False,
           "optimizer": optimizer, "cautious_wd": pretrain_cfg.get("cautious_wd", False),
           "muon_momentum": pretrain_cfg.get("muon_momentum", 0.95),
           "compile": True, "eval_every": 200, "loss_chunk": 2048}
    if pretrain_cfg.get("compile_modes"):
        # Compile the way the pretraining did. Where its config names the modes (the Intel-card config
        # names `default` alone), the autotuned mode is not for that hardware: there it wrote thousands
        # of kernel files and ran into the file quota before the first step (4 Dec 2026).
        cfg["compile_modes"] = list(pretrain_cfg["compile_modes"])
    return cfg


def sft_batch(micro_batch, grad_accum, pretrain_cfg: dict) -> tuple[int, int]:
    """(windows per micro-step, micro-steps per optimizer step). Left unset, a step is 32 windows, in
    micro-steps of the config's `sft_micro_batch` where it names one, else of 8, or of its
    `micro_batch` where that is smaller. A config names `sft_micro_batch` when fine-tuning needs more
    memory per window than pretraining did. On the 48 GB Intel cards 4 windows pretrain and 4 windows
    ran out of memory here; the likely reason (arithmetic, not a profile) is the mask that keeps
    packed conversations apart, with which every layer's whole attention matrix is held for the
    backward pass, about 22 GB at 4 windows."""
    if micro_batch:
        mb = int(micro_batch)
    elif pretrain_cfg.get("sft_micro_batch"):
        mb = int(pretrain_cfg["sft_micro_batch"])
    else:
        mb = min(8, int(pretrain_cfg.get("micro_batch", 8)))
    ga = int(grad_accum) if grad_accum else max(1, 32 // mb)
    return mb, ga


def load_examples(data: str, out: str, shuffle_seed: int, write: bool = True) -> tuple[list, int | None]:
    """The chat data in the order this run reads it, and that order (a seed, or None for the file's
    own). Mixed unless a negative seed asks for the file's order; a run that has started keeps the
    order it started with (posttrain.sft_data.data_order)."""
    order = data_order(out, None if shuffle_seed < 0 else shuffle_seed,
                       has_checkpoint=os.path.exists(os.path.join(out, "checkpoints", "latest.json")), write=write)
    return shuffled(load_chat_jsonl(data), order), order


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None, help="pretrained checkpoint to start from (weights only)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True, help="chat jsonl: one {'messages': [...]} per line")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="windows per micro-step (default 8, or the config's micro_batch where that is smaller)")
    ap.add_argument("--grad-accum", type=int, default=None, help="micro-steps per optimizer step (default: 32 windows a step)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--optimizer", default="config", help="config (the pretraining config's optimizer: matched, as the research report advises) | adamw | normuon")
    ap.add_argument("--replay-shards", default=None, help="pretraining shard dir to replay into SFT batches (data/shards_train)")
    ap.add_argument("--replay-frac", type=float, default=0.10, help="share of every batch that is replayed pretraining windows")
    ap.add_argument("--no-doc-mask", action="store_true", help="let packed conversations attend into each other (the old behaviour)")
    ap.add_argument("--shuffle-seed", type=int, default=0,
                    help="read the conversations in a mixed order fixed by this seed (negative: in the file's order, "
                         "one source after the other, as every run before 10 Dec 2026 did). A run that resumes keeps "
                         "the order it started with (<out>/data_order.json)")
    ap.add_argument("--warmup-frac", type=float, default=0.03, help="share of the steps spent warming up")
    ap.add_argument("--decay-frac", type=float, default=0.1,
                    help="share of the steps spent decaying to zero at the end. 0.1 suits a base that was already decayed; "
                         "a base taken from the constant-rate stretch (raw or merged) wants a higher --lr and about 0.5")
    ap.add_argument("--decay-shape", default="cosine", help="cosine | linear | 1-sqrt")
    args = ap.parse_args()

    device = D.pick_device(args.device)
    dinfo = D.init_distributed(device)    # multi-GPU when launched by torchrun; else a no-op
    world = dinfo["world"]
    mcfg = ModelConfig.from_yaml(args.config)
    torch.manual_seed(0)

    tok = UltraTokenizer(args.tokenizer)
    examples, order = load_examples(args.data, args.out, args.shuffle_seed, write=D.is_main())
    if D.is_main():
        print(f"[sft] {len(examples):,} conversations read " +
              ("in the file's order" if order is None else f"in a mixed order (seed {order})"), flush=True)
    ds = SFTDataset(examples, tok, mcfg.seq_len)
    if args.replay_shards and args.replay_frac > 0:   # 10% pretraining windows in every batch (report 3.1)
        ds = ReplayBlend(ds, PackedShardDataset(args.replay_shards, mcfg.seq_len), frac=args.replay_frac)

    model = MaxGPTUltra(mcfg)
    if not args.no_doc_mask:                  # packed conversations must not attend into each other
        model.doc_mask, model.doc_sep_id = True, tok.eos_id
    if args.init:
        load_checkpoint(args.init, model, optimizer=None, map_location=device)  # pretrained weights only

    # --micro-batch x --grad-accum is the number of windows per optimizer step (what sets the
    # dynamics). Split it over the GPUs: each rank does grad_accum/world micro-steps of
    # micro_batch/... windows so the total per step stays the same on 1 or 8 cards.
    _tr = load_yaml(args.config).get("train", {}) or {}
    micro_batch, grad_accum = sft_batch(args.micro_batch, args.grad_accum, _tr)
    windows = micro_batch * grad_accum
    ga_per_rank = max(1, grad_accum // world)
    mb_per_rank = max(1, windows // (world * ga_per_rank))
    if D.is_main() and mb_per_rank * ga_per_rank * world != windows:
        print(f"[sft] note: {windows} windows/step does not split evenly over {world} GPUs; "
              f"using {mb_per_rank * ga_per_rank * world}", flush=True)
    total_tokens = int(args.epochs * ds.n)
    _opt = (_tr.get("optimizer", "adamw") if args.optimizer == "config" else args.optimizer).lower()
    tcfg = sft_train_config(args, mb_per_rank, ga_per_rank * world, total_tokens, _opt, _tr)

    # chat-formatted sample prompts so the dashboard shows the assistant's replies improving
    from eval.harness import evaluate
    _prompts = ["Hello! How are you?", "Explain photosynthesis in one sentence.",
                "Write a haiku about the ocean.", "def fizzbuzz(n):"]
    eval_fn = lambda m, step: evaluate(m, tokenizer=tok, sample_prompts=_prompts, device=device, chat=True)

    trainer = Trainer(model, ds, tcfg, device, args.out, eval_fn=eval_fn, seed=0, stop_file=args.stop_file)
    resumed = trainer.resume_if_available()

    import signal
    signal.signal(signal.SIGINT, lambda *_: trainer.request_stop())
    try:
        signal.signal(signal.SIGTERM, lambda *_: trainer.request_stop())
    except (ValueError, OSError):
        pass

    if D.is_main():
        print(f"[sft] device={device} gpus={world} examples={len(examples)} sft_tokens={ds.n:,} "
              f"steps={trainer.total_steps} resumed={resumed} init={'yes' if args.init else 'no'}", flush=True)
    trainer.train(max_steps=args.max_steps)
    if D.is_main():
        print(f"[sft] done at step {trainer.step}; checkpoints in {args.out}", flush=True)
    D.cleanup()


if __name__ == "__main__":
    main()
