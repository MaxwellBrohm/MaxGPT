"""The MaxGPT-Ultra training loop.

Config-driven (the `train:` block of a YAML). Handles: WSD learning-rate schedule, mixed
precision on CUDA (bf16 where the card has it, else fp16 + dynamic loss scaling; fp32 on
CPU), gradient accumulation to a large effective batch, gradient clipping, optional z-loss,
optional gradient checkpointing + 8-bit AdamW (for the 1B on 12GB), multi-GPU via DDP
(launch with torchrun; see train/dist.py), periodic JSONL metric logging (for the
dashboard), time-based autosave, a divergence guard that rolls back to the last good
checkpoint on a NaN/Inf, and exact resume-from-latest.

Batch semantics: `micro_batch` is per GPU, `grad_accum` is the TOTAL number of micro-steps
per optimizer step across all GPUs (so tokens/step, and therefore the LR schedule, do not
change with the GPU count). Each rank runs grad_accum / world_size micro-steps.
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from contextlib import nullcontext

import torch

from .schedule import wsd_lr
from .checkpoint import CheckpointManager, load_checkpoint
from . import dist as D


def make_optimizer(model, lr, betas, weight_decay, use_8bit=False, kind="adamw", muon_opts=None, embed_wd=None):
    # weight decay on 2D+ tensors (matmuls/embeddings), none on 1D (norms/gains).
    # embed_wd: weight decay for the token embedding / LM head matrix. None = same as the other
    # matrices (the original behaviour); 0.0 is what NorMuon's 1.1B run and OLMo 2 use (decay on
    # the embedding shrinks its norm and buys nothing; docs/research_2026-11-18_restart.md section 4).
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    emb = {id(p) for n, p in model.named_parameters()
           if n.startswith(("tok_emb", "lm_head")) or n.endswith(("tok_emb.weight", "lm_head.weight"))}
    mats = [p for p in decay if id(p) not in emb]
    embs = [p for p in decay if id(p) in emb]
    emb_wd = weight_decay if embed_wd is None else float(embed_wd)
    groups = [{"params": mats, "weight_decay": weight_decay},
              {"params": embs, "weight_decay": emb_wd},
              {"params": no_decay, "weight_decay": 0.0}]
    on_cuda = torch.cuda.is_available() and any(p.is_cuda for g in groups for p in g["params"])
    on_xpu = any(p.device.type == "xpu" for g in groups for p in g["params"])
    if kind in ("muon", "normuon"):
        from .muon import Muon
        opts = dict(muon_opts or {})
        # Muon for the block matrices; AdamW (same lr) for embeddings, head, and 1D
        groups = [{"params": mats, "weight_decay": weight_decay, "use_muon": True},
                  {"params": embs, "weight_decay": emb_wd, "use_muon": False},
                  {"params": no_decay, "weight_decay": 0.0, "use_muon": False}]
        ns_dtype = None
        if on_cuda:
            ns_dtype = torch.bfloat16 if cuda_has_native_bf16() else torch.float16
        elif on_xpu and xpu_has_bf16():
            ns_dtype = torch.bfloat16
        return Muon(groups, lr=lr, weight_decay=weight_decay, betas=betas,
                    normalize=(kind == "normuon") or bool(opts.get("normalize", False)),
                    cautious=bool(opts.get("cautious_wd", False)), momentum=float(opts.get("momentum", 0.95)),
                    ns_dtype=ns_dtype)
    if use_8bit and on_cuda:
        try:
            import bitsandbytes as bnb
            # Paged 8-bit pages optimizer state to host RAM via CUDA unified memory, which only
            # oversubscribes on Linux. On Windows it cannot page and OOMs, so use plain 8-bit there.
            if platform.system() != "Windows":
                try:
                    return bnb.optim.PagedAdamW8bit(groups, lr=lr, betas=betas)   # frees ~2B/param of VRAM
                except Exception:
                    pass
            return bnb.optim.AdamW8bit(groups, lr=lr, betas=betas)
        except Exception as e:
            print(f"[train] bitsandbytes unavailable ({type(e).__name__}); using fp32 AdamW "
                  f"(optimizer state costs 8 bytes/param instead of 2)", flush=True)
    # fused=True runs the whole update in one kernel (CUDA only); same math as the default
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=on_cuda)


def cuda_has_native_bf16() -> bool:
    """True only when the GPU's tensor cores do bf16 (Ampere sm_80 and newer). PyTorch's
    is_bf16_supported() also says True for cards that merely EMULATE bf16 (Turing, Volta), and
    emulated bf16 is many times slower than fp16 there, so we ask about real hardware only."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:                                   # older torch: decide by compute capability
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def xpu_has_bf16() -> bool:
    """Intel GPUs: True when the card computes in bf16 (the Data Center GPU Max cards do)."""
    xpu = getattr(torch, "xpu", None)
    if xpu is None or not xpu.is_available():
        return False
    try:
        return bool(xpu.is_bf16_supported())
    except Exception:
        return False


def amp_dtype(precision: str | None, device: str):
    """Resolve the autocast dtype for this machine, or None for plain fp32.

    'auto' -> bf16 on cards that have it (Ampere+), else fp16; 'bf16' falls back to fp16 with
    a warning on cards without bf16 (Turing / Volta), because bf16 matmuls do not exist there.
    fp16 needs dynamic loss scaling (see Trainer) since its exponent range is tiny; the master
    weights, optimizer state and gradient accumulation stay fp32 in every mode, so the model
    quality is the same either way. CPU never autocasts. Intel GPUs ("xpu"): bf16 where the card
    has it, and plain fp32 otherwise (fp16 only when asked for).
    """
    p = (precision or "auto").lower()
    if device == "xpu":
        if p == "fp32":
            return None
        if p == "fp16":
            return torch.float16
        if p in ("bf16", "auto"):
            return torch.bfloat16 if xpu_has_bf16() else None
        raise ValueError(f"unknown precision {precision!r} (use auto | bf16 | fp16 | fp32)")
    if device != "cuda" or p == "fp32":
        return None
    has_bf16 = cuda_has_native_bf16()
    if p == "fp16":
        return torch.float16
    if p == "bf16" and not has_bf16:
        print("[train] this GPU has no bf16; using fp16 + loss scaling instead", flush=True)
        return torch.float16
    if p in ("bf16", "auto"):
        return torch.bfloat16 if has_bf16 else torch.float16
    raise ValueError(f"unknown precision {precision!r} (use auto | bf16 | fp16 | fp32)")


def _enable_fast_math() -> None:
    """TF32 matmuls + cuDNN autotuning. Faster on Ampere/Blackwell at negligible precision
    cost (we already train in bf16). No-op / harmless on CPU and on pre-Ampere cards."""
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


class Trainer:
    def __init__(self, model, data, tcfg: dict, device: str, out_dir: str,
                 eval_fn=None, seed: int = 0, stop_file: str | None = None):
        self.world = D.world_size()
        self.rank = D.rank()
        self.is_main = D.is_main()
        self.model = model.to(device)
        self.data = data
        self.tcfg = tcfg
        self.device = device
        self.eval_fn = eval_fn
        self.seed = seed
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.ckpt = CheckpointManager(os.path.join(out_dir, "checkpoints"),
                                      keep_last=int(tcfg.get("keep_last_k", 3)))
        self.log_path = os.path.join(out_dir, "metrics.jsonl")

        self.micro_batch = int(tcfg["micro_batch"])
        ga_total = int(tcfg["grad_accum"])
        # rank_shares: unequal micro-step counts per rank (in CUDA_VISIBLE_DEVICES order) for cards of
        # unequal speed; DDP waits for the slowest card every step, so a throttled card should carry
        # fewer micro-steps. Must sum to grad_accum. The gradient stays the exact same average over the
        # same grad_accum micro-batches (each rank scales its losses by the MEAN share, so the DDP
        # all-reduce mean equals the global mean); only the dealing changes.
        shares = tcfg.get("rank_shares")
        if shares and len(shares) == self.world and self.world > 1:
            shares = [int(n) for n in shares]
            if sum(shares) != ga_total or min(shares) < 1:
                raise ValueError(f"rank_shares {shares} must be >= 1 each and sum to grad_accum={ga_total}")
            self.rank_shares = shares
            self.grad_accum = shares[self.rank]             # micro-steps THIS rank runs per step
        else:
            if shares and self.world > 1 and self.is_main:
                print(f"[train] rank_shares has {len(shares)} entries but there are {self.world} ranks; using an equal split", flush=True)
            if ga_total % self.world:
                lo = (ga_total // self.world) * self.world
                raise ValueError(f"grad_accum={ga_total} must be a multiple of the GPU count ({self.world}); "
                                 f"use {max(lo, self.world)} or {lo + self.world}, or a GPU count that divides it")
            self.rank_shares = None
            self.grad_accum = ga_total // self.world        # micro-steps THIS rank runs per step
        self.loss_div = ga_total / self.world                # per-micro-step loss scale: mean share, so the all-reduced grad is the global mean
        self.ga_total = ga_total
        # auto-balance: every N steps each rank reports its measured micro-step speed and the shares are
        # re-dealt in proportion (smoothed), so throttling cards, a new power cap or a serviced card are
        # absorbed without anyone touching the config. Exact same gradient whatever the dealing.
        self.shares_auto = bool(tcfg.get("rank_shares_auto", True)) and self.world > 1
        self.shares_every = int(tcfg.get("rank_shares_every", 10))
        self.shares_smooth = float(tcfg.get("rank_shares_smooth", 0.5))   # weight of the new measurement
        self._micro_time = 0.0                                  # seconds spent in this step's no_sync micro-steps
        self._micro_n = 0
        self._speed_acc = []                                    # per-step measured speeds (micro-steps/s) since the last re-deal
        self.seq_len = data.seq_len
        self.tokens_per_step = self.micro_batch * ga_total * self.seq_len
        self.total_steps = max(1, int(float(tcfg["total_tokens"]) // self.tokens_per_step))
        self.warmup_steps = int(float(tcfg.get("warmup_tokens", 0)) // self.tokens_per_step)
        self.max_lr = float(tcfg["lr"])
        self.decay_frac = float(tcfg.get("decay_frac", 0.15))
        self.decay_shape = str(tcfg.get("decay_shape", "cosine"))
        self.grad_clip = float(tcfg.get("grad_clip", 1.0))
        self.z_loss = float(tcfg.get("z_loss", 0.0))
        self.betas = tuple(tcfg.get("betas", [0.9, 0.95]))
        self.wd = float(tcfg.get("weight_decay", 0.1))
        self.embed_wd = tcfg.get("embed_weight_decay")        # None = same as weight_decay; 0.0 = none on the embedding
        self.out_dir = out_dir
        # Permanent full checkpoints, never pruned: one every `milestone_tokens` (far rollback points
        # for a multi-day unattended run) and one at the last constant-LR step (decay_start.pt, the
        # branch point for comparing the decayed model with a constant-rate continuation after SFT).
        self.decay_start_step = int(self.total_steps * (1.0 - self.decay_frac))
        self.keep_decay_start = bool(tcfg.get("keep_decay_start", True))
        self.milestone_steps = int(float(tcfg.get("milestone_tokens", 0)) // self.tokens_per_step)
        # Gradient-norm watch (train/gradwatch.py): log a sustained 10x rise, stop cleanly on a 100x one.
        from .gradwatch import GradWatch
        self.gradwatch = GradWatch(alert_factor=float(tcfg.get("grad_alert_factor", 10.0)),
                                   alert_patience=int(tcfg.get("grad_alert_patience", 20)),
                                   halt_factor=float(tcfg.get("grad_halt_factor", 100.0)),
                                   halt_patience=int(tcfg.get("grad_halt_patience", 200)))
        self.gradwatch.seed_from_metrics(os.path.join(out_dir, "metrics.jsonl"))
        self.autosave_s = float(tcfg.get("autosave_minutes", 15)) * 60.0
        self.log_every = int(tcfg.get("log_every", 10))
        # weights-only snapshots through the decay phase (for end-of-run checkpoint averaging):
        # every `decay_weights_every` steps once the decay has started, keep the last `decay_weights_keep`
        self.decay_weights_every = int(tcfg.get("decay_weights_every", 2000))
        self.decay_weights_keep = int(tcfg.get("decay_weights_keep", 12))
        # The same weights-only snapshots at ANY point of the run, every `weights_every` steps (0 = off),
        # keeping the last `weights_keep`. They are what scripts/merge_weights.py averages to turn a
        # constant-rate checkpoint into a usable model without a decay run.
        self.weights_every = int(tcfg.get("weights_every", 0))
        self.weights_keep = int(tcfg.get("weights_keep", 20))
        self._last_weights_step = -1
        # At these steps the snapshots that exist are set aside for good (<run>/kept/step_XXXXXXXX), so
        # a model can still be averaged from them after the run has gone far past: the 20B and 50B
        # comparison models of a run that does not stop there.
        self.weights_keep_at = {int(x) for x in (tcfg.get("weights_keep_at_steps") or [])}
        # With `weights_archive: true` every snapshot also gets a name in <run>_archive/checkpoints the
        # moment one is written, before the run prunes its older ones: the whole series of a long run
        # stays, to average any stretch of it later and to study how the model changed on the way.
        self.weights_archive = bool(tcfg.get("weights_archive", False))
        self.eval_every = int(tcfg.get("eval_every", 0))
        # Duty cycle: the share of wall time the cards may work. 0.6 means every step is followed by
        # an idle pause of 2/3 of its own duration, which cuts average power and heat by ~40% with no
        # change to the training itself (same steps, same data, same result, 1/0.6 x the wall time).
        # A number in <out_dir>/DUTY overrides the config while the run is going (re-read every 10
        # steps), so a limit an administrator asks for can be applied without a restart.
        self.duty_cycle = min(1.0, max(0.05, float(tcfg.get("duty_cycle", 1.0))))
        self.duty_file = os.path.join(out_dir, "DUTY")

        # Decay-phase data annealing (docs/research_2026-09-22.md 2.3): once the shards exist, blend
        # them in from the decay start (or an explicit step), ramping up over ramp_tokens.
        an = tcfg.get("anneal") or {}
        self.anneal_missing = None      # set to the path when annealing is configured but its shards are absent
        if an.get("shards") and hasattr(data, "_read"):
            from data.loader import PackedShardDataset as _PSD, AnnealBlend
            adir = str(an["shards"])
            if os.path.exists(os.path.join(adir, "meta.json")):
                start = an.get("start", "decay")
                start_step = int(self.total_steps * (1.0 - self.decay_frac)) if start == "decay" else int(start)
                data = AnnealBlend(data, _PSD(adir, data.seq_len), frac=float(an.get("frac", 0.4)),
                                   start_step=start_step, ramp_tokens=float(an.get("ramp_tokens", 1e9)),
                                   tokens_per_step=self.tokens_per_step)
                self.data = data
                if self.is_main:
                    print(f"[train] annealing: {adir} blended in at {float(an.get('frac', 0.4)):.0%} of each step "
                          f"from step {start_step:,} (ramp over {data.ramp_steps:,} steps)", flush=True)
            else:
                # Training may start before the anneal shards are built (they are needed only from the
                # decay on), but the decay phase happens once: reaching it without them stops the run
                # (see train()) unless the config says anneal.optional: true.
                if not bool(an.get("optional", False)):
                    self.anneal_missing = adir
                if self.is_main:
                    print(f"[train] anneal shards not found at {adir}: annealing is OFF for now"
                          + ("" if an.get("optional") else "; the run will stop at the decay start if they are still missing"),
                          flush=True)
        if hasattr(data, "shard"):                          # each rank reads its own slice of every step
            if self.rank_shares:
                data.shard(self.rank, self.world, shares=[n * self.micro_batch for n in self.rank_shares])
            elif hasattr(data, "set_step"):                 # a blend always deals in step blocks
                data.shard(self.rank, self.world, shares=[self.grad_accum * self.micro_batch] * self.world)
            else:
                data.shard(self.rank, self.world)
        if self.shares_auto and not self.rank_shares and hasattr(data, "shard"):
            # start balanced; the first re-deal comes after shares_every measured steps
            self.rank_shares = [self.grad_accum] * self.world
            data.shard(self.rank, self.world, shares=[n * self.micro_batch for n in self.rank_shares])

        self.model.grad_checkpointing = bool(tcfg.get("grad_checkpointing", False))
        self.model.loss_chunk = int(tcfg.get("loss_chunk", 0))   # >0 -> chunked, memory-light loss
        self.amp_dtype = amp_dtype(tcfg.get("precision", "auto"), device)
        self.use_amp = self.amp_dtype is not None
        # fp16 has no room for small gradients, so the loss is multiplied by a large scale before
        # backward and the gradients divided by it before clipping/stepping (exact: powers of two).
        # A step whose gradients overflow is skipped and the scale shrinks; it grows back slowly.
        # On CPU with precision=fp16 the scaler runs without autocast (the test path).
        use_scaler = (self.amp_dtype == torch.float16) or \
                     (device == "cpu" and str(tcfg.get("precision", "")).lower() == "fp16")
        self.scaler = torch.amp.GradScaler(device, enabled=use_scaler,
                                           init_scale=float(tcfg.get("loss_scale_init", 2.0 ** 16)))
        self.optimizer = make_optimizer(self.model, self.max_lr, self.betas, self.wd,
                                        bool(tcfg.get("optimizer_8bit", False)),
                                        kind=str(tcfg.get("optimizer", "adamw")).lower(),
                                        muon_opts={"cautious_wd": tcfg.get("cautious_wd", False),
                                                   "momentum": tcfg.get("muon_momentum", 0.95)},
                                        embed_wd=self.embed_wd)
        _enable_fast_math()
        # "whole" (the gradient as one piece) is used only where a test exchange on this job's own cards has
        # just come back right in every value; where it has not, PyTorch's 25 MB pieces carry the gradient
        asked = tcfg.get("ddp_bucket_mb")
        self.bucket_mb = D.settle_bucket_setting(self.model, asked)
        self.net = D.wrap_ddp(self.model, bucket_mb=self.bucket_mb)   # DDP wrapper (or the model itself)
        self._ddp = self.net is not self.model
        self._grads_bound = False    # DDP: True once .grad tensors are views into the all-reduce buckets
        # torch.compile fuses kernels for a large throughput win (CUDA only). It shares params
        # with self.model, so the optimizer / save / load keep using the uncompiled handle. We try
        # the most aggressive mode first and drop a tier at a time on failure
        # (max-autotune -> default -> eager), so we always end up running.
        # tiers default to autotuned kernels WITHOUT CUDA graphs: with graphs, the checkpointed chunked
        # loss re-runs a compiled subgraph inside backward and overwrites graph outputs the rest of the
        # backward still needs (torch raises "accessing tensor output of CUDAGraphs that has been overwritten")
        self._compile_modes = (list(tcfg.get("compile_modes", ["max-autotune-no-cudagraphs", "default"]))
                               if bool(tcfg.get("compile", False)) and device in ("cuda", "xpu") else [])
        self._amp_kind = "xpu" if device == "xpu" else "cuda"   # what torch.autocast is told the device is
        self.fwd = self._make_fwd()
        self.step = 0
        self._last_save = time.time()
        self._t0 = time.time()
        self._stop = False           # set by request_stop() (e.g. Ctrl-C)
        self.stop_file = stop_file    # GUI pause: presence of this file => checkpoint + exit
        self._rollbacks_at = (-1, 0)  # (step, count): give up after repeated rollbacks at one step
        if self.is_main:
            prec = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[self.amp_dtype]
            prec += " + loss scaling" if self.scaler.is_enabled() else ""
            print(f"[train] precision={prec} optimizer={type(self.optimizer).__name__} "
                  f"gpus={self.world} micro_batch={self.micro_batch}/gpu grad_accum={ga_total} total "
                  f"({'shares ' + str(self.rank_shares) if self.rank_shares else str(self.grad_accum) + '/gpu'}) "
                  f"-> {self.tokens_per_step:,} tokens/step", flush=True)
            if self.weights_archive and (self.weights_every > 0 or self.decay_weights_every > 0):
                print(f"[train] every weight snapshot also gets a name in {self.ckpt.archive_dir()} "
                      f"(weights_archive: true)", flush=True)
            if self._ddp and asked not in (None, ""):
                # what DDP itself holds, so the log shows the setting reached it
                aside = "" if self.bucket_mb == asked else ", set aside: the test exchange of one piece was not exact"
                print(f"[train] the gradient travels between the cards in pieces of up to "
                      f"{self.net.bucket_bytes_cap / 2 ** 20:,.0f} MB (ddp_bucket_mb: {asked}{aside})", flush=True)
                if aside:
                    # a marker for whoever watches the run: this node's exchange of one large piece is wrong
                    with open(os.path.join(out_dir, "EXCHANGE_WRONG"), "a", encoding="utf-8") as f:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} on {platform.node().split('.')[0]}, {self.world} "
                                f"processes: one piece of {D.gradient_values(self.model):,} values came back with wrong "
                                f"values; this job trains with 25 MB pieces (ddp_bucket_mb: {asked} set aside)\n")

    def _make_fwd(self):
        """Compile self.net with the next available mode; eager if none left."""
        while self._compile_modes:
            mode = self._compile_modes[0]
            try:
                f = torch.compile(self.net, mode=(None if mode == "default" else mode), dynamic=False)
                if self.is_main:
                    print(f"[train] torch.compile(mode={mode})", flush=True)
                return f
            except Exception as e:
                if self.is_main:
                    print(f"[train] compile setup mode={mode} failed ({type(e).__name__}); next tier", flush=True)
                self._compile_modes.pop(0)
        return self.net

    @staticmethod
    def _release_compile_memory() -> None:
        """A failed compiled attempt can leave autotune workspaces / a CUDA-graph pool behind;
        give that VRAM back before the next tier runs (a real OOM must not cascade)."""
        import gc
        try:
            import torch._dynamo
            torch._dynamo.reset()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            torch.xpu.empty_cache()

    def request_stop(self) -> None:
        self._stop = True

    def _should_stop(self) -> bool:
        # rank 0 decides, everyone follows: a stop must be unanimous or the ranks desync
        mine = self._stop or bool(self.stop_file and os.path.exists(self.stop_file))
        return D.broadcast_flag(mine)

    # --- helpers ---
    def _set_lr(self, lr: float) -> None:
        for g in self.optimizer.param_groups:
            g["lr"] = lr

    def _micro_forward(self, sync: bool = True):
        if os.environ.get("MAXGPT_TEST_SLOW_RANK") == str(self.rank):      # test hook: pretend this card is slow
            time.sleep(float(os.environ.get("MAXGPT_TEST_SLOW_SECS", "0.05")))
        x, y = self.data.next_batch(self.micro_batch, self.device)
        ctx = (torch.autocast(device_type=self._amp_kind, dtype=self.amp_dtype)
               if self.use_amp else nullcontext())
        # DDP: skip the gradient all-reduce on every micro-step but the last one of the step
        nosync = self.net.no_sync() if (not sync and hasattr(self.net, "no_sync")) else nullcontext()
        with ctx, nosync:
            while True:
                try:
                    _, loss = self.fwd(x, y, z_loss_weight=self.z_loss)
                    break
                except Exception as e:
                    if self._compile_modes:             # a compiled mode failed at runtime -> next tier
                        if self.is_main:
                            print(f"[train] compiled forward failed ({type(e).__name__}: "
                                  f"{str(e).splitlines()[0][:160]}); dropping a compile tier", flush=True)
                        self._compile_modes.pop(0)
                        self._release_compile_memory()
                        self.fwd = self._make_fwd()
                    else:
                        raise
            loss_scaled = self.scaler.scale(loss / self.loss_div)
            loss_scaled.backward()
        # clone: under max-autotune the forward is a CUDA graph whose output buffers are reused by
        # the next replay; keeping the raw output alive across micro-steps raises "accessing tensor
        # output of CUDAGraphs that has been overwritten" (found on the Lambda box)
        return loss.detach().clone()

    def _log(self, rec: dict) -> None:
        if not self.is_main:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _bind_grads(self) -> None:
        """DDP memory: under no_sync autograd would allocate a second, standalone copy of every
        gradient (a whole model's worth) next to DDP's all-reduce buckets. One synced backward of a
        ZERO loss on the first batch binds each .grad to its bucket view; from then on grads are
        zeroed in place instead of dropped, so every micro-step accumulates straight into the
        buckets. Done once per run, as exactly one collective on every rank (which keeps ranks with
        unequal micro-step shares in lockstep); the batch is rewound and used again for real."""
        state = self.data.state_dict()
        x, y = self.data.next_batch(self.micro_batch, self.device)
        ctx = (torch.autocast(device_type=self._amp_kind, dtype=self.amp_dtype) if self.use_amp else nullcontext())
        with ctx:
            _, loss = self.fwd(x, y, z_loss_weight=self.z_loss)
        (loss * 0.0).backward()
        self.optimizer.zero_grad(set_to_none=False)
        self.data.load_state_dict(state)
        self._grads_bound = True

    def _accumulate(self):
        """grad_accum micro-steps of forward+backward; returns the summed (detached) loss."""
        if self._ddp and not self._grads_bound:
            self._bind_grads()
        self.optimizer.zero_grad(set_to_none=not self._ddp)
        loss_sum = None
        t0 = time.time()
        for i in range(self.grad_accum):
            loss = self._micro_forward(sync=(i == self.grad_accum - 1))   # all-reduce only on the last one
            # accumulate on-device (detached); one GPU->CPU sync per step instead of per micro-step
            loss_sum = loss if loss_sum is None else loss_sum + loss
            if i == self.grad_accum - 2:                        # time the no_sync micro-steps only (no all-reduce wait)
                self._sync_device()
                self._micro_time, self._micro_n = time.time() - t0, self.grad_accum - 1
        if self.grad_accum == 1:                                # a single micro-step: time the whole thing
            self._sync_device()
            self._micro_time, self._micro_n = time.time() - t0, 1
        return loss_sum

    def _sync_device(self) -> None:
        """Wait for the card to finish what it was handed, so a wall-clock time means something."""
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "xpu":
            torch.xpu.synchronize()

    def _rebalance_shares(self) -> None:
        """Re-deal grad_accum across ranks in proportion to each rank's measured speed (all ranks
        compute the identical result from the same all-reduced vector). Called at step boundaries."""
        if not self.shares_auto or self._micro_n == 0:
            return
        self._speed_acc.append(self._micro_n / max(self._micro_time, 1e-6))
        if len(self._speed_acc) < self.shares_every:
            return
        my_speed = sum(self._speed_acc) / len(self._speed_acc)
        self._speed_acc = []
        vec = torch.zeros(self.world, dtype=torch.float64, device=D.reduce_device())
        vec[self.rank] = my_speed
        D.all_reduce_sum(vec)
        speeds = vec.tolist()
        target = [self.ga_total * sp / sum(speeds) for sp in speeds]
        blended = [(1 - self.shares_smooth) * old + self.shares_smooth * new for old, new in zip(self.rank_shares, target)]
        shares = [max(1, int(round(b))) for b in blended]
        while sum(shares) != self.ga_total:                     # fix rounding, one unit at a time
            i = max(range(self.world), key=lambda r: blended[r] - shares[r]) if sum(shares) < self.ga_total \
                else min(range(self.world), key=lambda r: (blended[r] - shares[r], -shares[r]))
            if sum(shares) > self.ga_total and shares[i] <= 1:
                i = max(range(self.world), key=lambda r: shares[r])
            shares[i] += 1 if sum(shares) < self.ga_total else -1
        if shares != self.rank_shares:
            if self.is_main:
                print(f"[train] rank shares {self.rank_shares} -> {shares} (measured speeds "
                      f"{', '.join(f'{sp:.2f}' for sp in speeds)} micro-steps/s)", flush=True)
            self.rank_shares = shares
            self.grad_accum = shares[self.rank]
            if hasattr(self.data, "shard"):
                self.data.shard(self.rank, self.world, shares=[n * self.micro_batch for n in shares])

    # --- one optimizer step (grad_accum micro-steps) ---
    def train_step(self) -> dict:
        lr = wsd_lr(self.step, total_steps=self.total_steps, warmup_steps=self.warmup_steps,
                    decay_frac=self.decay_frac, max_lr=self.max_lr, decay_shape=self.decay_shape)
        self._set_lr(lr)
        if hasattr(self.data, "set_step"):                  # annealing blend: the mix depends on the step
            self.data.set_step(self.step)
        data_state = self.data.state_dict()          # so a compile-tier failure can replay this exact step
        while True:
            try:
                loss_sum = self._accumulate()
                break
            except Exception as e:
                if not self._compile_modes:          # eager already: a real error
                    raise
                # a compiled tier failed somewhere in forward/backward: drop it and redo the whole step
                # on the next tier with the same batches (grads zeroed, loader rewound)
                if self.is_main:
                    print(f"[train] compiled step failed ({type(e).__name__}: {str(e).splitlines()[0][:160]}); "
                          f"dropping a compile tier and replaying the step", flush=True)
                self._compile_modes.pop(0)
                self._release_compile_memory()
                self.fwd = self._make_fwd()
                self.optimizer.zero_grad(set_to_none=not self._ddp)
                self.data.load_state_dict(data_state)
        self.scaler.unscale_(self.optimizer)                # grads back to true scale before clipping
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip))
        # global mean loss over all micro-steps of the step (exact with unequal shares too)
        loss_avg = float(D.all_reduce_sum(loss_sum.clone()) / (self.loss_div * self.world))
        loss_ok, grad_ok = math.isfinite(loss_avg), math.isfinite(gnorm)
        # fp16: non-finite GRADIENTS are a routine overflow (the scaler skips the step and halves
        # the scale); only a non-finite LOSS is a real divergence. Without a scaler both are.
        overflow = self.scaler.is_enabled() and loss_ok and not grad_ok
        diverged = (not loss_ok) or (not grad_ok and not overflow)
        if not diverged:
            self.scaler.step(self.optimizer)                # no-op update when grads overflowed
            self.scaler.update()
            self.step += 1
        rec = {"step": self.step, "loss": loss_avg, "lr": lr, "grad_norm": gnorm, "diverged": diverged}
        if not diverged:
            self._rebalance_shares()
        if self.rank_shares and self.world > 1:
            rec["rank_shares"] = list(self.rank_shares)
        if hasattr(self.data, "frac_at") and self.data.frac_at() > 0:
            rec["anneal_frac"] = round(self.data.frac_at(), 4)
        if self.scaler.is_enabled():
            rec["loss_scale"] = float(self.scaler.get_scale())
            if overflow:
                rec["overflow"] = True
        return rec

    # --- checkpoint / resume ---
    def save(self, best: bool = False, metrics: dict | None = None) -> None:
        if self.is_main:                                    # one writer; every rank holds the same weights
            self.ckpt.save(model=self.model, optimizer=self.optimizer, step=self.step,
                           data_state=self.data.state_dict(),
                           model_cfg=dict(vars(self.model.cfg)), train_cfg=self.tcfg,
                           seed=self.seed, best=best, metrics=metrics,
                           extra={"scaler": self.scaler.state_dict()} if self.scaler.is_enabled() else None)
        self._last_save = time.time()

    def _rollback(self) -> bool:
        path = self.ckpt.latest_path()
        if not path:
            return False
        ck = load_checkpoint(path, self.model, self.optimizer, map_location=self.device)
        self.step = int(ck["step"])
        if ck.get("data_state"):
            self.data.load_state_dict(ck["data_state"])
        sc = (ck.get("extra") or {}).get("scaler")
        if sc and self.scaler.is_enabled():
            self.scaler.load_state_dict(sc)
        return True

    def resume_if_available(self) -> bool:
        return self._rollback()

    def _read_duty(self, current: float) -> float:
        """The duty cycle in force: <out_dir>/DUTY if present and sane, else the config value."""
        duty = self.duty_cycle
        try:
            with open(self.duty_file, encoding="utf-8") as f:
                duty = min(1.0, max(0.05, float(f.read().strip())))
        except (OSError, ValueError):
            pass
        if duty != current and self.is_main:
            print(f"[train] duty cycle -> {duty:.2f} (idle {1/duty - 1:.2f} x each step's time)", flush=True)
        return duty

    # --- main loop ---
    def train(self, max_steps: int | None = None, pause_at_step: int | None = None) -> None:
        """max_steps: at most this many MORE steps (testing). pause_at_step: an ABSOLUTE step to stop
        at on purpose, the same place however often the run is restarted on the way. A run that stops
        there leaves a PAUSED marker so a job chain does not carry on past it; the schedule is
        untouched, so removing the marker and running without the pause continues the same run."""
        target = self.total_steps if max_steps is None else min(self.total_steps, self.step + max_steps)
        pause_at = int(pause_at_step) if pause_at_step else None
        if pause_at is not None:
            target = min(target, max(pause_at, self.step))
        self._t0 = time.time()
        self._log({"step": self.step, "event": "meta", "total_steps": self.total_steps,
                   "tokens_per_step": self.tokens_per_step})
        duty = self._read_duty(1.0)
        t_step = time.time()
        while self.step < target:
            if self._should_stop():        # GUI pause / Ctrl-C: save and exit cleanly
                self._log({"step": self.step, "event": "paused"})
                break
            if self.anneal_missing and self.step >= self.decay_start_step:
                # the one-shot decay phase must not run without its data: stop here, loudly
                self._log({"step": self.step, "event": "anneal_missing", "shards": self.anneal_missing})
                if self.is_main:
                    with open(os.path.join(self.out_dir, "ANNEAL_MISSING"), "w", encoding="utf-8") as f:
                        json.dump({"step": int(self.step), "shards": self.anneal_missing}, f)
                    print(f"[train] STOPPING at the decay start (step {self.step:,}): the anneal shards are not at "
                          f"{self.anneal_missing}. Build them (or fix train.anneal.shards), delete ANNEAL_MISSING, restart.",
                          flush=True)
                break
            rec = self.train_step()
            if self.step % 10 == 0:
                duty = self._read_duty(duty)
            if duty < 1.0:                 # idle so the cards work only `duty` of the wall time
                busy = time.time() - t_step
                idle = busy * (1.0 / duty - 1.0)
                time.sleep(idle)
                rec["duty"], rec["duty_busy_s"], rec["duty_idle_s"] = duty, round(busy, 4), round(idle, 4)
            t_step = time.time()
            if rec["diverged"]:
                self._log({**rec, "event": "divergence"})
                if not self._rollback():
                    raise RuntimeError(f"divergence at step {rec['step']} with no checkpoint to roll back to")
                at, n = self._rollbacks_at
                self._rollbacks_at = (self.step, n + 1 if at == self.step else 1)
                if self._rollbacks_at[1] >= 3:   # the same data keeps blowing up: stop instead of looping forever
                    raise RuntimeError(f"diverged 3 times in a row after rolling back to step {self.step}")
                continue
            if self.step % self.log_every == 0:
                dt = time.time() - self._t0
                self._t0 = time.time()
                rec["tok_per_s"] = self.tokens_per_step * self.log_every / max(dt, 1e-6)
                self._log(rec)
            if self.eval_every and self.eval_fn and self.step % self.eval_every == 0:
                if self.is_main:               # eval on rank 0 only; the others wait at the barrier
                    self._log({"step": self.step, "event": "eval", **self.eval_fn(self.model, self.step)})
                    self.model.train()  # eval_fn flips to eval(); restore train so chunked-loss/checkpoint stay active
                D.barrier()
            self._watch_gradients(rec)
            self._maybe_milestone()
            if time.time() - self._last_save >= self.autosave_s:
                self.save()
            self._maybe_save_weights()
            self._maybe_keep_weights()
        self.save()  # final checkpoint
        self._maybe_save_weights(force=(self.step >= self.total_steps))   # a snapshot at the true end, not at a pause
        if self.is_main and self.step >= self.total_steps:                # tells a job chain there is nothing left to do
            with open(os.path.join(self.out_dir, "DONE"), "w", encoding="utf-8") as f:
                json.dump({"step": int(self.step), "total_steps": int(self.total_steps)}, f)
        elif self.is_main and pause_at is not None and self.step >= pause_at:
            self._log({"step": self.step, "event": "paused_at", "pause_at_step": pause_at})
            with open(os.path.join(self.out_dir, "PAUSED"), "w", encoding="utf-8") as f:
                json.dump({"step": int(self.step), "pause_at_step": pause_at, "total_steps": int(self.total_steps)}, f)
            print(f"[train] PAUSED on purpose at step {self.step:,} of {self.total_steps:,}. Delete PAUSED and run "
                  f"without the pause to continue this same run.", flush=True)

    def _watch_gradients(self, rec: dict) -> None:
        """Feed this step's gradient norm to the watch; log an alert, or stop cleanly on a halt."""
        verdict = self.gradwatch.feed(float(rec.get("grad_norm", float("nan"))))
        if not verdict:
            return
        info = {"step": self.step, "event": f"grad_{verdict}", "grad_norm": rec.get("grad_norm"),
                "baseline": self.gradwatch.floor}
        self._log(info)
        if self.is_main:
            print(f"[train] gradient norm {verdict}: {info['grad_norm']:.3g} against a baseline of "
                  f"{info['baseline']:.3g} at step {self.step}" + ("; stopping (see GRAD_HALT)" if verdict == "halt" else ""),
                  flush=True)
        if verdict == "halt":
            if self.is_main:
                with open(os.path.join(self.out_dir, "GRAD_HALT"), "w", encoding="utf-8") as f:
                    json.dump(info, f)
            self.request_stop()

    def _maybe_milestone(self) -> None:
        """Save the permanent checkpoints described in __init__ when this step is one of theirs."""
        names = []
        if self.milestone_steps > 0 and self.step > 0 and self.step % self.milestone_steps == 0:
            names.append(f"milestone_{self.step:08d}")
        if self.keep_decay_start and self.step == self.decay_start_step and self.step > 0:
            names.append("decay_start")
        if not names:
            return
        self.save()
        if self.is_main:
            for name in names:
                self.ckpt.keep_copy(name)

    def _maybe_keep_weights(self) -> None:
        """At a step named in `weights_keep_at_steps`: set the weight snapshots of this moment aside
        (CheckpointManager.keep_weights). A failure is logged and never stops the training."""
        if not self.is_main or self.step not in self.weights_keep_at:
            return
        name = f"step_{self.step:08d}"
        try:
            n = self.ckpt.keep_weights(name)
            self._log({"step": self.step, "event": "weights_kept", "name": name, "snapshots": n})
            print(f"[train] step {self.step:,}: {n} weight snapshot(s) set aside in kept/{name}", flush=True)
        except Exception as e:
            self._log({"step": self.step, "event": "weights_keep_failed", "error": f"{type(e).__name__}: {e}"[:300]})
            print(f"[train] WARNING: could not set the weight snapshots aside at step {self.step:,} "
                  f"({type(e).__name__}: {e}); training goes on", flush=True)

    def _maybe_save_weights(self, force: bool = False) -> None:
        """Rank 0 writes a weights-only snapshot on the decay-phase cadence, on the whole-run cadence
        (`weights_every`), and at the very end."""
        if not self.is_main or (self.decay_weights_every <= 0 and self.weights_every <= 0):
            return
        decay_start = int(self.total_steps * (1.0 - self.decay_frac))
        due = self.decay_weights_every > 0 and self.step >= decay_start and self.step % self.decay_weights_every == 0
        due = due or (self.weights_every > 0 and self.step % self.weights_every == 0)
        if (due or force) and self.step != self._last_weights_step and self.step > 0:
            keep = self.weights_keep if self.weights_every > 0 else self.decay_weights_keep
            self.ckpt.save_weights(self.model, self.step, keep=keep,
                                   before_prune=self._archive_weights if self.weights_archive else None)
            self._last_weights_step = self.step

    def _archive_weights(self) -> None:
        """Between writing a weight snapshot and pruning the older ones: every snapshot that exists gets a
        name in the archive (CheckpointManager.archive_weights). A failure is logged and never stops the
        training; the run then keeps only its own newest snapshots, as it would without an archive."""
        try:
            n, new = self.ckpt.archive_weights()
            self._log({"step": self.step, "event": "weights_archived", "new": new, "snapshots": n})
        except Exception as e:
            self._log({"step": self.step, "event": "weights_archive_failed", "error": f"{type(e).__name__}: {e}"[:300]})
            print(f"[train] WARNING: could not archive the weight snapshots at step {self.step:,} "
                  f"({type(e).__name__}: {e}); training goes on", flush=True)
