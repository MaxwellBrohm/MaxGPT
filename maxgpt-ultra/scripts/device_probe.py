"""What does one card of any kind do with this model?

Forward and backward at a given micro-batch on random tokens: tokens per second and peak memory.
No data, no optimizer, no checkpoint. It runs on cuda, on xpu (Intel GPUs), on mps and on cpu,
so a few minutes on one card answer whether a kind of hardware is worth porting the trainer to.

    python scripts/device_probe.py --config configs/ultra_h100.yaml --device xpu --micro-batch 4
    python scripts/device_probe.py --config configs/proxy/base.yaml --device cpu --micro-batch 1 --steps 2 --seq-len 128
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def pick_device(want: str, torch) -> str:
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def backend(device: str, torch):
    """The module with synchronize / memory calls for this device, or None."""
    kind = device.split(":")[0]
    return {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None), "mps": getattr(torch, "mps", None)}.get(kind)


def sync(mod) -> None:
    if mod is not None and hasattr(mod, "synchronize"):
        mod.synchronize()


def peak_gb(mod) -> "float | None":
    for name in ("max_memory_allocated", "driver_allocated_memory"):
        fn = getattr(mod, name, None) if mod is not None else None
        if fn is not None:
            try:
                return fn() / 2**30
            except Exception:
                continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="auto", help="cuda, xpu, mps, cpu or auto")
    ap.add_argument("--micro-batch", type=int, default=None, help="sequences per forward (default: the config's)")
    ap.add_argument("--seq-len", type=int, default=None, help="tokens per sequence (default: the model's)")
    ap.add_argument("--steps", type=int, default=8, help="timed forward+backward passes")
    ap.add_argument("--warmup", type=int, default=2, help="passes before timing starts")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--compile", default="none", help="none, or a torch.compile mode (default, max-autotune-no-cudagraphs)")
    ap.add_argument("--matmul", action="store_true", help="also time a plain 8192 x 8192 matrix product")
    ap.add_argument("--json", default=None, help="write the result here as one JSON object")
    args = ap.parse_args()

    import torch
    from cfg import load_yaml
    from model.config import ModelConfig
    from model.model import MaxGPTUltra

    raw = load_yaml(args.config)
    tcfg = raw.get("train", {})
    mcfg = ModelConfig.from_yaml(args.config)
    device = pick_device(args.device, torch)
    kind = device.split(":")[0]
    mod = backend(device, torch)
    out = {"torch": torch.__version__, "device": device, "config": args.config, "precision": args.precision,
           "compile": args.compile}
    try:
        if kind == "cuda":
            out["card"] = torch.cuda.get_device_name(0)
        elif kind == "xpu":
            out["card"] = torch.xpu.get_device_name(0)
            out["cards_visible"] = torch.xpu.device_count()
    except Exception as e:
        out["card"] = f"unknown ({type(e).__name__})"
    print(f"[probe] torch {out['torch']} on {device} ({out.get('card', kind)})", flush=True)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.precision]
    use_amp = dtype is not None and kind in ("cuda", "xpu", "cpu")

    def amp():
        return torch.autocast(device_type=kind, dtype=dtype) if use_amp else torch.autocast(device_type="cpu", enabled=False)

    if args.matmul:
        a = torch.randn(8192, 8192, device=device)
        b = torch.randn(8192, 8192, device=device)
        times = []
        for i in range(6):
            sync(mod)
            t0 = time.time()
            with amp():
                c = a @ b
            float(c[0, 0])
            sync(mod)
            times.append(time.time() - t0)
        out["matmul_8192_s"] = round(statistics.median(times[1:]), 4)
        print(f"[probe] 8192 x 8192 matrix product ({args.precision}): {out['matmul_8192_s']} s", flush=True)
        del a, b, c

    torch.manual_seed(0)
    t0 = time.time()
    model = MaxGPTUltra(mcfg)
    model.grad_checkpointing = bool(tcfg.get("grad_checkpointing", False))
    model.loss_chunk = int(tcfg.get("loss_chunk", 0))
    model = model.to(device)
    model.train()
    out["params_m"] = round(model.num_params() / 1e6, 1)
    out["build_s"] = round(time.time() - t0, 1)
    fwd = model
    if args.compile != "none":
        fwd = torch.compile(model, mode=args.compile)
    B = int(args.micro_batch or tcfg.get("micro_batch", 1))
    T = int(args.seq_len or mcfg.seq_len)
    zw = float(tcfg.get("z_loss", 0.0))
    out.update(micro_batch=B, seq_len=T)
    print(f"[probe] {out['params_m']}M parameters built in {out['build_s']} s; micro-batch {B} x {T} tokens", flush=True)

    times, loss_val = [], None
    for i in range(args.warmup + args.steps):
        x = torch.randint(0, mcfg.vocab_size, (B, T), device=device)
        y = torch.randint(0, mcfg.vocab_size, (B, T), device=device)
        sync(mod)
        t0 = time.time()
        with amp():
            _, loss = fwd(x, y, z_loss_weight=zw)
        loss.backward()
        loss_val = float(loss.detach())
        sync(mod)
        dt = time.time() - t0
        model.zero_grad(set_to_none=False)
        tag = "warm-up" if i < args.warmup else "timed"
        print(f"[probe] pass {i + 1} ({tag}): {dt:.3f} s, {B * T / dt:,.0f} tokens/s, loss {loss_val:.3f}", flush=True)
        if i >= args.warmup:
            times.append(dt)
    if not (loss_val == loss_val and abs(loss_val) < 1e6):
        print(f"[probe] FAILED: the loss is {loss_val}", flush=True)
        return 1
    med = statistics.median(times)
    out["s_per_pass"] = round(med, 4)
    out["tokens_per_s"] = int(B * T / med)
    out["peak_gb"] = (lambda v: None if v is None else round(v, 1))(peak_gb(mod))
    out["loss"] = round(loss_val, 3)
    print(f"[probe] RESULT: {out['tokens_per_s']:,} tokens/s forward+backward at micro-batch {B}, "
          f"peak memory {out['peak_gb']} GB", flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
