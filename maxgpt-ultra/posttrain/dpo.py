"""DPO (Direct Preference Optimization) - post-training after SFT.

DPO improves response quality from preference pairs (prompt, chosen, rejected) without a
separate reward model or RL loop. It nudges the policy to raise the log-prob of `chosen`
and lower that of `rejected`, relative to a frozen reference (the SFT model), with a KL
anchor so it doesn't drift too far. Loss (Rafailov et al., 2023):

    L = -log sigmoid( beta * [ (logp_pol(chosen) - logp_ref(chosen))
                               - (logp_pol(rejected) - logp_ref(rejected)) ] )

Examples: {"prompt": [messages up to the user turn], "chosen": str, "rejected": str}.
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from tokenizer.tokenizer import IM_END
from train.schedule import wsd_lr
from train.trainer import make_optimizer, amp_dtype
from train.checkpoint import CheckpointManager, load_checkpoint
from train import dist as D


_AUTOCAST_DEVICES = ("cuda", "xpu")             # the cards torch.autocast runs bf16/fp16 on here
_CUDA_GRAPH_MODES = ("max-autotune", "reduce-overhead")   # compile modes that capture CUDA graphs


def _autocast(device: str, dtype):
    """The mixed-precision context for `device`: torch.autocast on an NVIDIA ("cuda") or Intel
    ("xpu") card with a dtype, a do-nothing context otherwise (CPU, MPS, or plain fp32)."""
    if dtype is not None and device in _AUTOCAST_DEVICES:
        return torch.autocast(device_type=device, dtype=dtype)
    return nullcontext()


def _precision_label(device: str, dtype) -> str:
    """What the forward really runs in, for the start-up line: fp32 wherever _autocast does nothing."""
    if dtype is None or device not in _AUTOCAST_DEVICES:
        return "fp32"
    return {torch.bfloat16: "bf16", torch.float16: "fp16 + loss scaling"}[dtype]


def _compile_tiers(tcfg: dict, device: str) -> list:
    """torch.compile modes to try in order, [] for eager. Off unless tcfg["compile"] is true, and only on
    an NVIDIA or Intel card. An Intel card is never asked for CUDA graphs: those modes are left out, and
    if nothing is left, plain "default" is used (pretraining on these cards runs compile_modes: [default])."""
    if not bool(tcfg.get("compile", False)) or device not in _AUTOCAST_DEVICES:
        return []
    if device == "cuda":
        return list(tcfg.get("compile_modes", ["max-autotune", "default"]))
    asked = list(tcfg.get("compile_modes", ["default"]))
    kept = [m for m in asked if m not in _CUDA_GRAPH_MODES]
    return kept or (["default"] if asked else [])


def sequence_logprobs(model, ids: torch.Tensor, mask: torch.Tensor, chunk: int = 0) -> torch.Tensor:
    """Sum of log-probs of the response tokens (where mask is True) for each sequence.
    Right-padding is safe: causal attention means pad tokens never affect earlier tokens,
    and padded positions are masked out of the sum. chunk>0 reads each token's logprob as
    (gather - logsumexp) in row-chunks, so the full [B,T,vocab] float softmax never forms."""
    logits, _ = model(ids)
    logits = logits[:, :-1, :]                       # position t predicts token t+1
    tgt = ids[:, 1:, None]
    if chunk:
        flat = logits.reshape(-1, logits.size(-1))
        tflat = ids[:, 1:].reshape(-1, 1)
        parts = []
        for i in range(0, flat.size(0), chunk):
            lc = flat[i:i + chunk].float()
            parts.append(lc.gather(-1, tflat[i:i + chunk]).squeeze(-1) - torch.logsumexp(lc, dim=-1))
        tok_logp = torch.cat(parts).reshape(logits.size(0), logits.size(1))
    else:
        logp = torch.log_softmax(logits.float(), dim=-1)
        tok_logp = logp.gather(-1, tgt).squeeze(-1)
    m = mask[:, 1:].to(tok_logp.dtype)
    return (tok_logp * m).sum(-1)


def dpo_loss(policy, ref, batch, beta: float = 0.1, chunk: int = 0, length_norm: bool = True,
             sft_weight: float = 0.0):
    """DPO loss on one batch of (chosen, rejected) pairs.

    length_norm=True is length-normalized DPO (Tulu 3): each sequence's log-ratio is divided by
    its response token count before the difference, so a longer response cannot win just by
    being longer (vanilla DPO's known failure mode, very visible in a small chat model that
    starts rambling). The research report measured LN-DPO 47.3 vs vanilla 46.2 vs SFT 42.6.
    sft_weight>0 adds that much of the chosen response's per-token NLL as a regularizer
    (too much collapses DPO back into SFT). All arithmetic is fp32: the log-probs come back as
    fp32 sums and the reference ones are stored in fp32, because at beta 0.1 the loss is a
    difference of differences that fp16 rounding would swallow (the Turing trap)."""
    cids, cm, rids, rm = batch[:4]
    # batch carries precomputed (ref_c, ref_r) when the frozen reference was cached up front
    ref_c, ref_r = (batch[4], batch[5]) if len(batch) >= 6 else (None, None)
    pol_c = sequence_logprobs(policy, cids, cm, chunk)
    pol_r = sequence_logprobs(policy, rids, rm, chunk)
    if ref_c is None:
        with torch.no_grad():
            ref_c = sequence_logprobs(ref, cids, cm, chunk)
            ref_r = sequence_logprobs(ref, rids, rm, chunk)
    len_c = cm[:, 1:].sum(-1).clamp(min=1).to(pol_c.dtype)      # response tokens actually scored
    len_r = rm[:, 1:].sum(-1).clamp(min=1).to(pol_r.dtype)
    gap_c, gap_r = pol_c - ref_c, pol_r - ref_r
    if length_norm:
        gap_c, gap_r = gap_c / len_c, gap_r / len_r
    logits = beta * (gap_c - gap_r)
    loss = -F.logsigmoid(logits).mean()
    chosen_nll = (-pol_c / len_c).mean()                         # per-token NLL of the chosen response
    if sft_weight > 0:
        loss = loss + sft_weight * chosen_nll
    chosen_reward = float((beta * gap_c).mean().detach())        # stats are logging-only -> detach
    rejected_reward = float((beta * gap_r).mean().detach())
    stats = {"dpo_loss": float(loss.detach()), "reward_margin": chosen_reward - rejected_reward,
             "chosen_reward": chosen_reward, "rejected_reward": rejected_reward,
             "acc": float((logits > 0).float().mean()), "chosen_nll": float(chosen_nll.detach()),
             "chosen_len": float(len_c.mean()), "rejected_len": float(len_r.mean())}
    return loss, stats


class DPODataset:
    def __init__(self, examples: list[dict], tok, seq_len: int):
        self.seq_len = seq_len
        self.pad = tok.pad_id
        self.items = []
        self.dropped = 0            # pairs whose responses could not be kept inside seq_len
        for ex in examples:
            p = tok.encode(tok.render_chat(ex["prompt"], add_generation_prompt=True))

            def build(text):
                # The response is the signal, so it is kept whole and the PROMPT is trimmed from the
                # left when the pair does not fit (the 2026-09-26 dry run found pairs whose long
                # prompt pushed the whole response past seq_len, leaving nothing to score).
                r = tok.encode(f"{text}{IM_END}\n")[:seq_len - 1]
                pp = p[-(seq_len - len(r)):] if len(p) > seq_len - len(r) else p
                ids = pp + r
                mask = [False] * len(pp) + [True] * len(r)
                return ids, mask

            cid, cm = build(ex["chosen"])
            rid, rm = build(ex["rejected"])
            if not any(cm[1:]) or not any(rm[1:]):
                self.dropped += 1
                continue
            self.items.append((cid, cm, rid, rm))
        self.pos = 0
        self.rank, self.world = 0, 1   # multi-GPU: see shard()
        self.ref_c = None   # per-item cached reference logprobs (filled by precompute_ref)
        self.ref_r = None

    def shard(self, rank: int, world: int) -> None:
        """Multi-GPU: of every `world` consecutive batches, rank r takes the r-th. `pos` stays
        the global position (identical on every rank), so one optimizer step across all ranks
        consumes exactly the pairs a single GPU would have."""
        assert 0 <= rank < world
        self.rank, self.world = rank, world

    def __len__(self):
        return len(self.items)

    def _pad(self, seqs, masks):
        T = max(len(s) for s in seqs)
        ids = np.full((len(seqs), T), self.pad, dtype=np.int64)
        mk = np.zeros((len(seqs), T), dtype=bool)
        for i, (s, m) in enumerate(zip(seqs, masks)):
            ids[i, :len(s)] = s
            mk[i, :len(m)] = m
        return torch.from_numpy(ids), torch.from_numpy(mk)

    def next_batch(self, bs: int, device: str = "cpu"):
        base = self.pos + self.rank * bs
        idx = [(base + i) % len(self.items) for i in range(bs)]
        batch = [self.items[i] for i in idx]
        self.pos = (self.pos + self.world * bs) % len(self.items)
        cids, cm = self._pad([b[0] for b in batch], [b[1] for b in batch])
        rids, rm = self._pad([b[2] for b in batch], [b[3] for b in batch])
        out = [cids.to(device), cm.to(device), rids.to(device), rm.to(device)]
        if self.ref_c is not None:   # precomputed reference logprobs -> the ref forwards are skipped
            out.append(torch.tensor([self.ref_c[i] for i in idx], dtype=torch.float32, device=device))
            out.append(torch.tensor([self.ref_r[i] for i in idx], dtype=torch.float32, device=device))
        return tuple(out)

    @torch.no_grad()
    def precompute_ref(self, ref_model, device: str = "cpu", batch_size: int = 8,
                       chunk: int = 0, amp_dtype=None, rank: int = 0, world: int = 1) -> int:
        """Compute + cache the frozen reference logprobs for every pair, once.
        Right-padding + causal attention make sequence_logprobs padding-invariant, so a pair's
        value is identical regardless of how it is batched. Caching it here is therefore exactly
        what the loop would compute on the fly, just done a single time instead of every step.
        Multi-GPU: batches are dealt round-robin over ranks (rank r does batches r, r+world, ...);
        the untouched entries stay 0 so the caller can simply SUM the ranks' arrays."""
        ref_model.eval()
        n = len(self.items)
        rc, rr = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        ctx = _autocast(device, amp_dtype)
        for bi, s in enumerate(range(0, n, batch_size)):
            if bi % world != rank:
                continue
            items = self.items[s:s + batch_size]
            cids, cm = self._pad([b[0] for b in items], [b[1] for b in items])
            rids, rm = self._pad([b[2] for b in items], [b[3] for b in items])
            with ctx:
                c = sequence_logprobs(ref_model, cids.to(device), cm.to(device), chunk)
                r = sequence_logprobs(ref_model, rids.to(device), rm.to(device), chunk)
            rc[s:s + len(items)] = c.float().cpu().numpy()
            rr[s:s + len(items)] = r.float().cpu().numpy()
        self.ref_c, self.ref_r = rc, rr
        return n

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, s):
        self.pos = int(s.get("pos", 0)) % max(1, len(self.items))


class DPOTrainer:
    def __init__(self, policy, ref, data: DPODataset, tcfg: dict, device: str, out_dir: str,
                 beta: float = 0.1, seed: int = 0, stop_file: str | None = None,
                 eval_fn=None, eval_every: int = 0, length_norm: bool = True, sft_weight: float = 0.0,
                 ref_cache: str | None = None):
        self.world, self.rank, self.is_main = D.world_size(), D.rank(), D.is_main()
        self.policy = policy.to(device)
        self.ref = ref.to(device)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.ref.eval()
        self.data = data
        self.device = device
        self.beta = beta
        self.length_norm, self.sft_weight = bool(length_norm), float(sft_weight)
        self.ref_cache = ref_cache          # a shared reference-logprob cache (the beta sweep reuses one)
        self.seed = seed
        self.stop_file = stop_file
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.ckpt = CheckpointManager(os.path.join(out_dir, "checkpoints"), keep_last=int(tcfg.get("keep_last_k", 2)))
        self.log_path = os.path.join(out_dir, "metrics.jsonl")

        # batch_size = pairs per micro-step ACROSS all GPUs (each rank takes its share);
        # grad_accum = micro-steps per optimizer step, which every rank runs in full.
        # pairs/step = batch_size * grad_accum whatever the GPU count.
        self.batch_size = max(1, int(tcfg.get("batch_size", 8)) // self.world)
        self.grad_accum = int(tcfg.get("grad_accum", 1))
        self.total_steps = int(tcfg["total_steps"])
        self.warmup_steps = int(tcfg.get("warmup_steps", max(1, self.total_steps // 20)))
        self.max_lr = float(tcfg.get("lr", 5e-6))
        self.decay_frac = float(tcfg.get("decay_frac", 0.1))
        self.grad_clip = float(tcfg.get("grad_clip", 1.0))
        self.autosave_s = float(tcfg.get("autosave_minutes", 15)) * 60.0
        self.log_every = int(tcfg.get("log_every", 10))
        self.policy.grad_checkpointing = bool(tcfg.get("grad_checkpointing", False))
        self.optimizer = make_optimizer(self.policy, self.max_lr, tuple(tcfg.get("betas", [0.9, 0.95])),
                                        float(tcfg.get("weight_decay", 0.0)), bool(tcfg.get("optimizer_8bit", False)),
                                        kind=str(tcfg.get("optimizer", "adamw")).lower(),
                                        muon_opts={"cautious_wd": tcfg.get("cautious_wd", False),
                                                   "momentum": tcfg.get("muon_momentum", 0.95)})
        self.eval_fn = eval_fn
        self.eval_every = int(eval_every or tcfg.get("eval_every", 0))
        from train.trainer import _enable_fast_math
        _enable_fast_math()
        self.amp_dtype = amp_dtype(tcfg.get("precision", "auto"), device)
        self.use_amp = self.amp_dtype is not None
        use_scaler = (self.amp_dtype == torch.float16) or \
                     (device == "cpu" and str(tcfg.get("precision", "")).lower() == "fp16")
        self.scaler = torch.amp.GradScaler(device, enabled=use_scaler)   # fp16 loss scaling (see Trainer)
        self.logp_chunk = int(tcfg.get("logp_chunk", 0))
        self.data.shard(self.rank, self.world)
        # the reference never changes, so compute its logprobs once and free the model (big VRAM win)
        if bool(tcfg.get("precompute_ref", True)):
            self._precompute_reference()
        self.net = D.wrap_ddp(self.policy)      # DDP wrapper when multi-GPU (shares the policy's params)
        self._ddp = self.net is not self.policy
        self._grads_bound = False               # see Trainer.train_step: grads live in the DDP buckets
        # tiered torch.compile of the policy (NVIDIA or Intel card); it shares params, so save/load use self.policy
        self._compile_modes = _compile_tiers(tcfg, device)
        self.fwd = self._make_fwd()
        self.step = 0
        self._last_save = time.time()
        self._stop = False
        if self.is_main:
            prec = _precision_label(device, self.amp_dtype)
            print(f"[dpo] precision={prec} gpus={self.world} pairs/micro-step={self.batch_size}/gpu "
                  f"grad_accum={self.grad_accum}/gpu -> {self.batch_size * self.grad_accum * self.world} pairs/step", flush=True)

    def request_stop(self):
        self._stop = True

    def _log(self, rec):
        if not self.is_main:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _make_fwd(self):
        # variable padded lengths per batch -> compile dynamic so it doesn't recompile every shape
        while self._compile_modes:
            mode = self._compile_modes[0]
            try:
                f = torch.compile(self.net, mode=(None if mode == "default" else mode), dynamic=True)
                if self.is_main:
                    print(f"[dpo] torch.compile(mode={mode})", flush=True)
                return f
            except Exception as e:
                if self.is_main:
                    print(f"[dpo] compile setup mode={mode} failed ({type(e).__name__}); next tier", flush=True)
                self._compile_modes.pop(0)
        return self.net

    def _ref_fingerprint(self) -> float:
        with torch.no_grad():
            ps = list(self.ref.parameters())
            return sum(float(p.detach().float().sum()) for p in (ps[:4] + ps[-4:]))

    def _drop_ref(self) -> None:
        self.ref = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "xpu":
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and hasattr(xpu, "empty_cache"):
                xpu.empty_cache()

    def _precompute_reference(self) -> None:
        n = len(self.data)
        fp = self._ref_fingerprint()
        cache = self.ref_cache or os.path.join(self.out_dir, "ref_logps.npz")
        D.barrier()                 # every rank must see the same cache state before deciding
        if os.path.exists(cache):   # reuse across resumes; fingerprint guards against a changed SFT init
            try:
                d = np.load(cache)
                if len(d["c"]) == n and abs(float(d["fp"]) - fp) < 1e-2:
                    self.data.ref_c = d["c"].astype(np.float32)
                    self.data.ref_r = d["r"].astype(np.float32)
                    if self.is_main:
                        print(f"[dpo] loaded cached reference logprobs ({n} pairs)", flush=True)
                    self._drop_ref()
                    return
            except Exception:
                pass
        t = time.time()
        if self.is_main:
            print(f"[dpo] precomputing frozen-reference logprobs for {n} pairs (one-time"
                  f"{f', split across {self.world} GPUs' if self.world > 1 else ''}) ...", flush=True)
        self.data.precompute_ref(self.ref, self.device, batch_size=max(1, self.batch_size),
                                 chunk=self.logp_chunk, amp_dtype=self.amp_dtype,
                                 rank=self.rank, world=self.world)
        if self.world > 1:          # each rank filled a disjoint share (zeros elsewhere): sum them up
            both = torch.stack([torch.from_numpy(self.data.ref_c), torch.from_numpy(self.data.ref_r)]).to(D.reduce_device())
            D.all_reduce_sum(both)
            self.data.ref_c, self.data.ref_r = both[0].cpu().numpy(), both[1].cpu().numpy()
        if self.is_main:
            try:                    # atomic write so a rank can never read a half-written cache
                with open(cache + ".tmp", "wb") as f:
                    np.savez(f, c=self.data.ref_c, r=self.data.ref_r, fp=np.float32(fp))
                os.replace(cache + ".tmp", cache)
            except Exception:
                pass
            print(f"[dpo] reference logprobs ready in {time.time() - t:.0f}s (reference model freed)", flush=True)
        self._drop_ref()

    def _dpo_forward(self, batch, sync: bool = True):
        ctx = _autocast(self.device, self.amp_dtype)
        nosync = self.net.no_sync() if (not sync and hasattr(self.net, "no_sync")) else nullcontext()
        while True:
            try:
                with ctx, nosync:
                    loss, stats = dpo_loss(self.fwd, self.ref, batch, self.beta, self.logp_chunk,
                                           self.length_norm, self.sft_weight)
                    self.scaler.scale(loss / self.grad_accum).backward()
                    return stats
            except Exception as e:
                if self._compile_modes:           # a compiled mode failed at runtime -> drop a tier
                    if self.is_main:
                        print(f"[dpo] compiled forward failed ({type(e).__name__}: "
                              f"{str(e).splitlines()[0][:160]}); dropping a compile tier", flush=True)
                    self._compile_modes.pop(0)
                    self.fwd = self._make_fwd()
                else:
                    raise

    def step_once(self) -> dict:
        lr = wsd_lr(self.step, total_steps=self.total_steps, warmup_steps=self.warmup_steps,
                    decay_frac=self.decay_frac, max_lr=self.max_lr)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        if self._ddp and not self._grads_bound:      # see Trainer._bind_grads: one synced zero-loss backward
            state = self.data.state_dict()
            batch = self.data.next_batch(self.batch_size, self.device)
            ctx = _autocast(self.device, self.amp_dtype)
            with ctx:
                loss, _ = dpo_loss(self.fwd, self.ref, batch, self.beta, self.logp_chunk,
                                   self.length_norm, self.sft_weight)
            (loss * 0.0).backward()
            self.optimizer.zero_grad(set_to_none=False)
            self.data.load_state_dict(state)
            self._grads_bound = True
        self.optimizer.zero_grad(set_to_none=not self._ddp)
        agg = {}
        for i in range(self.grad_accum):
            stats = self._dpo_forward(self.data.next_batch(self.batch_size, self.device),
                                      sync=(i == self.grad_accum - 1))
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v / self.grad_accum
        if self.world > 1:          # average the logging stats so every rank sees (and decides on) the same numbers
            keys = sorted(agg)
            vals = D.all_reduce_mean(torch.tensor([agg[k] for k in keys], dtype=torch.float64, device=D.reduce_device()))
            agg = dict(zip(keys, vals.tolist()))
        self.scaler.unscale_(self.optimizer)
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip))
        loss_ok, grad_ok = math.isfinite(agg["dpo_loss"]), math.isfinite(gnorm)
        overflow = self.scaler.is_enabled() and loss_ok and not grad_ok   # fp16: skip + shrink scale, not a divergence
        if (not loss_ok) or (not grad_ok and not overflow):
            return {"step": self.step, "diverged": True, **agg}
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        rec = {"step": self.step, "loss": agg["dpo_loss"], "lr": lr, "grad_norm": gnorm, "diverged": False, **agg}
        if self.scaler.is_enabled():
            rec["loss_scale"] = float(self.scaler.get_scale())
            if overflow:
                rec["overflow"] = True
        return rec

    def save(self):
        if self.is_main:
            self.ckpt.save(model=self.policy, optimizer=self.optimizer, step=self.step,
                           data_state=self.data.state_dict(), model_cfg=dict(vars(self.policy.cfg)),
                           train_cfg={"dpo": True, "beta": self.beta}, seed=self.seed,
                           extra={"scaler": self.scaler.state_dict()} if self.scaler.is_enabled() else None)
        self._last_save = time.time()

    def resume_if_available(self) -> bool:
        path = self.ckpt.latest_path()
        if not path:
            return False
        ck = load_checkpoint(path, self.policy, self.optimizer, map_location=self.device)
        self.step = int(ck["step"])
        if ck.get("data_state"):
            self.data.load_state_dict(ck["data_state"])
        sc = (ck.get("extra") or {}).get("scaler")
        if sc and self.scaler.is_enabled():
            self.scaler.load_state_dict(sc)
        return True

    def train(self, max_steps: int | None = None):
        target = self.total_steps if max_steps is None else min(self.total_steps, self.step + max_steps)
        # meta line so the dashboard can draw the projection + progress bar + ETA for DPO too
        tps = self.batch_size * self.grad_accum * self.world * 2 * self.data.seq_len   # chosen+rejected tokens/step, all GPUs
        self._log({"step": self.step, "event": "meta", "total_steps": self.total_steps, "tokens_per_step": tps})
        t0 = time.time()
        while self.step < target:
            if D.broadcast_flag(self._stop or (self.stop_file and os.path.exists(self.stop_file))):
                self._log({"step": self.step, "event": "paused"})   # rank 0 decides; unanimous by broadcast
                break
            rec = self.step_once()
            if rec.get("diverged"):
                self._log({**rec, "event": "divergence"})
                if not self.resume_if_available():
                    raise RuntimeError("DPO diverged with no checkpoint to roll back to")
                continue
            if self.step % self.log_every == 0:
                dt = time.time() - t0
                t0 = time.time()
                rec["tok_per_s"] = tps * self.log_every / max(dt, 1e-6)
                self._log(rec)
            if self.eval_every and self.eval_fn and self.step % self.eval_every == 0:
                if self.is_main:
                    self._log({"step": self.step, "event": "eval", **self.eval_fn(self.policy, self.step)})
                    self.policy.train()
                D.barrier()
            if time.time() - self._last_save >= self.autosave_s:
                self.save()
        self.save()


PREF_SOURCES = {
    # UltraFeedback-binarized: the original plan (Zephyr's data).
    "ultrafeedback": {"name": "HuggingFaceH4/ultrafeedback_binarized", "split": "train_prefs", "min_margin": None},
    # UltraMix: the preference mix that ranked first for a 1B SFT model in the research report's
    # sweep (docs/research_2026-09-22.md 3.2: SFT 33.29 -> UltraMix 38.74 average, IFEval +14,
    # GSM8K +15). The exact 190k cut in the paper is not public; this is the authors' unfiltered
    # 273k release with the same fields, filtered here to pairs whose reward-model margin is
    # positive (chosen really scored above rejected), which is the preference filter.
    "ultramix": {"name": "ketchup123/ultramix_no_pref_filter", "split": "train", "min_margin": 0.0},
}


def pair_margin_ok(ex: dict, min_margin: float) -> bool:
    """True unless the row carries reward-model scores AND chosen - rejected < min_margin."""
    c, r = ex.get("chosen_instruct_reward"), ex.get("rejected_instruct_reward")
    if c is None or r is None:
        return True
    try:
        return float(c) - float(r) >= min_margin
    except (TypeError, ValueError):
        return True


def pair_language_ok(ex: dict, language: str | None) -> bool:
    """True unless the row names a language and it is another one (UltraMix: "EN", "ZH", ...)."""
    have = ex.get("language")
    return language is None or have is None or str(have).strip().upper() == language.upper()


def pair_safe(ex: dict) -> bool:
    """True unless the row carries a Llama Guard verdict and it is not "safe" (UltraMix writes
    "unsafe" and the category, such as "unsafe\\nS5")."""
    verdict = ex.get("llama_guard_2")
    return verdict is None or str(verdict).strip().lower() == "safe"


def build_pref_jsonl(out_path: str, n: int = 60000,
                     name: str = "HuggingFaceH4/ultrafeedback_binarized", split: str = "train_prefs",
                     min_margin: float | None = None, language: str | None = "EN", safe_only: bool = True,
                     decontaminator=None, load=None, stats: dict | None = None) -> int:
    """Stream a preference dataset into {"prompt":[...], "chosen":str, "rejected":str} jsonl
    for DPO (needs datasets + network, unless `load()` hands the rows over). Rows are the
    ultrafeedback layout: `prompt` text and `chosen`/`rejected` as message lists whose last message
    is the response (UltraMix shares it). A pair is left out when
      - its chosen_instruct_reward - rejected_instruct_reward is below min_margin,
      - its `language` is not `language` (this model is English; 6% of UltraMix is not),
      - `safe_only` and its `llama_guard_2` verdict is not "safe" (4% of UltraMix),
      - its prompt or either answer overlaps the evaluation suite (`decontaminator`, a
        posttrain.sft_data.Decontaminator), or
      - the same prompt with the same two answers was written already.
    Each test applies only where the row has the column, so UltraFeedback, which has none of
    them, is read as before. Until Dec 2026 only the margin was looked at. `stats`, if given, is
    filled with how many pairs each test left out."""
    if load is None:
        from datasets import load_dataset
        load = lambda: load_dataset(name, split=split, streaming=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    st = {"written": 0, "dropped_language": 0, "dropped_unsafe": 0, "dropped_contaminated": 0,
          "dropped_duplicate": 0, "dropped_margin": 0}
    seen = set()
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in load():
            prompt, chosen, rejected = ex.get("prompt"), ex.get("chosen"), ex.get("rejected")
            if not (prompt and chosen and rejected):
                continue
            if min_margin is not None and not pair_margin_ok(ex, min_margin):
                st["dropped_margin"] += 1
                continue
            if not pair_language_ok(ex, language):
                st["dropped_language"] += 1
                continue
            if safe_only and not pair_safe(ex):
                st["dropped_unsafe"] += 1
                continue
            try:
                c, r = chosen[-1]["content"], rejected[-1]["content"]
            except Exception:
                continue
            if not (c and r):
                continue
            if decontaminator is not None and any(decontaminator.is_contaminated(t) for t in (prompt, c, r)):
                st["dropped_contaminated"] += 1
                continue
            key = hash((prompt, c, r))
            if key in seen:
                st["dropped_duplicate"] += 1
                continue
            seen.add(key)
            f.write(json.dumps({"prompt": [{"role": "user", "content": prompt}],
                                "chosen": c, "rejected": r}) + "\n")
            st["written"] += 1
            if st["written"] >= n:
                break
    if stats is not None:
        stats.clear()
        stats.update(st)
    return st["written"]
