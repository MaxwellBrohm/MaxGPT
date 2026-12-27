"""CPU smoke test for DPO.

With the policy initialized equal to the frozen reference, the DPO loss should start at
about ln(2) and the reward margin at ~0. After a few steps of preferring `chosen` over
`rejected`, the loss should drop and the margin should grow positive.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_dpo.py
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/

import torch

from model import ModelConfig, MaxGPTUltra
from tokenizer.tokenizer import train_tokenizer, UltraTokenizer
from tokenizer.tokenizer import IM_END
from posttrain.dpo import DPODataset, DPOTrainer, dpo_loss, sequence_logprobs

TOK = "/tmp/maxgpt_ultra_dpo_tok.json"
OUT = "/tmp/maxgpt_ultra_dpo_run"

CORPUS = ["say a b x y the assistant answers the user with a short reply yes no good",
          "You are a helpful assistant. say a then b, say x then y, reply done."] * 200

PREFS = [
    {"prompt": [{"role": "user", "content": "say a"}], "chosen": "a", "rejected": "b"},
    {"prompt": [{"role": "user", "content": "say x"}], "chosen": "x", "rejected": "y"},
] * 40


def main() -> None:
    print("=" * 72)
    print("MaxGPT-Ultra DPO smoke test")
    print("=" * 72)

    train_tokenizer(iter(CORPUS), vocab_size=700, out_path=TOK)
    tok = UltraTokenizer(TOK)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=96, n_layers=2, n_heads=4,
                      n_kv_heads=2, mlp_hidden=192, seq_len=24)
    policy = MaxGPTUltra(cfg)
    ref = copy.deepcopy(policy)            # reference == policy at the start
    data = DPODataset(PREFS, tok, seq_len=24)

    print("\n[1] sequence_logprobs shape")
    b = data.next_batch(4)
    lp = sequence_logprobs(policy, b[0], b[1])
    assert lp.shape == (4,), lp.shape
    print(f"  per-sequence logprobs shape {tuple(lp.shape)} ✓")

    print("\n[2] initial loss ~ ln(2), margin ~ 0 (policy == reference)")
    _, s0 = dpo_loss(policy, ref, data.next_batch(8), beta=0.1)
    print(f"  loss={s0['dpo_loss']:.3f} (ln2={math.log(2):.3f})  margin={s0['reward_margin']:+.3f}")
    assert abs(s0["dpo_loss"] - math.log(2)) < 0.05 and abs(s0["reward_margin"]) < 1e-3

    print("\n[4] length-normalized DPO: the log-ratio gap is per token; vanilla is per sequence")
    import posttrain.dpo as PD
    real_slp = PD.sequence_logprobs
    # chosen: 10 scored tokens, policy -10 vs reference -11 (gap +1, +0.1 per token)
    # rejected: 2 scored tokens, policy -3 vs reference -3 (gap 0)
    cm = torch.zeros(1, 11, dtype=torch.bool); cm[0, 1:] = True          # 10 response tokens after position 0
    rm = torch.zeros(1, 3, dtype=torch.bool);  rm[0, 1:] = True          # 2 response tokens
    fake = {"c": torch.tensor([-10.0]), "r": torch.tensor([-3.0])}
    PD.sequence_logprobs = lambda model, ids, mask, chunk=0: fake["c"] if ids.size(1) == 11 else fake["r"]
    try:
        batch = (torch.zeros(1, 11, dtype=torch.long), cm, torch.zeros(1, 3, dtype=torch.long), rm,
                 torch.tensor([-11.0]), torch.tensor([-3.0]))
        ln_loss, ln_stats = PD.dpo_loss(None, None, batch, beta=0.5, length_norm=True)
        va_loss, va_stats = PD.dpo_loss(None, None, batch, beta=0.5, length_norm=False)
        expect_ln = -math.log(torch.sigmoid(torch.tensor(0.5 * (1.0 / 10 - 0.0))).item())
        expect_va = -math.log(torch.sigmoid(torch.tensor(0.5 * (1.0 - 0.0))).item())
        assert abs(float(ln_loss) - expect_ln) < 1e-6 and abs(float(va_loss) - expect_va) < 1e-6, (float(ln_loss), expect_ln, float(va_loss), expect_va)
        assert ln_stats["chosen_len"] == 10.0 and ln_stats["rejected_len"] == 2.0 and abs(ln_stats["chosen_nll"] - 1.0) < 1e-6
        aux_loss, _ = PD.dpo_loss(None, None, batch, beta=0.5, length_norm=True, sft_weight=0.3)
        assert abs(float(aux_loss) - (expect_ln + 0.3 * 1.0)) < 1e-6, float(aux_loss)
    finally:
        PD.sequence_logprobs = real_slp
    assert PD.pair_margin_ok({"chosen_instruct_reward": 2.0, "rejected_instruct_reward": 1.0}, 0.0)
    assert not PD.pair_margin_ok({"chosen_instruct_reward": 1.0, "rejected_instruct_reward": 2.0}, 0.0)
    assert PD.pair_margin_ok({"prompt": "no reward columns"}, 0.0)
    print(f"  LN loss {float(ln_loss):.4f} (gap 0.1/token) vs vanilla {float(va_loss):.4f} (gap 1/sequence); aux NLL adds 0.3 x 1.0; margin filter ✓")

    print("\n[5] a pair with a prompt longer than the context keeps its whole response (prompt trimmed from the left)")
    long_prompt = [{"role": "user", "content": " ".join(["say a"] * 60)}]
    dl = DPODataset([{"prompt": long_prompt, "chosen": "a", "rejected": "b"}], tok, seq_len=24)
    assert len(dl) == 1 and dl.dropped == 0, (len(dl), dl.dropped)
    cid, cm, rid, rm = dl.items[0]
    assert len(cid) <= 24 and sum(cm) == len(tok.encode("a" + IM_END + "\n")) and cm[-1] is True, (len(cid), sum(cm))
    assert tok.decode([t for t, m in zip(cid, cm) if m]).startswith("a"), "the response must be the scored part"
    huge = DPODataset([{"prompt": long_prompt, "chosen": " ".join(["x"] * 200), "rejected": "b"}], tok, seq_len=24)
    assert len(huge) == 1 and sum(huge.items[0][1]) == 23, "a response longer than the context is cut to fit, never emptied"
    print(f"  {len(cid)}-token pair: response tokens all kept ({sum(cm)}), prompt cut to {len(cid) - sum(cm)} ✓")

    print("\n[3] after DPO, loss falls and the preference margin grows")
    data.pos = 0
    tcfg = {"batch_size": 4, "grad_accum": 1, "total_steps": 60, "warmup_steps": 5,
            "lr": 1e-3, "decay_frac": 0.1, "autosave_minutes": 9999, "log_every": 1000}
    trainer = DPOTrainer(policy, ref, data, tcfg, device="cpu", out_dir=OUT, beta=0.1, seed=0)
    trainer.train(max_steps=60)
    _, sN = dpo_loss(policy, ref, data.next_batch(8), beta=0.1)
    print(f"  loss {s0['dpo_loss']:.3f} -> {sN['dpo_loss']:.3f}   "
          f"margin {s0['reward_margin']:+.3f} -> {sN['reward_margin']:+.3f}   acc={sN['acc']:.2f}")
    assert sN["dpo_loss"] < s0["dpo_loss"] - 0.05, "DPO loss did not decrease"
    assert sN["reward_margin"] > 0.02, "preference margin did not grow"
    assert sN["acc"] >= 0.75, "policy does not prefer chosen on most pairs"
    print("  policy now prefers the chosen responses ✓")

    check_intel_cards(tok, cfg)

    print("\n" + "=" * 72)
    print("ALL CHECKS PASSED ✅")
    print("=" * 72)


class _FakeXpu:
    """Stands in for torch.xpu on a machine without an Intel card."""
    def __init__(self, with_empty_cache=True):
        self.emptied = 0
        if with_empty_cache:
            self.empty_cache = self._empty

    def _empty(self):
        self.emptied += 1

    def is_available(self):
        return True


def _swap_xpu(new):
    """Put `new` in place of torch.xpu (None removes it); returns a function that puts the real one back."""
    had, real = hasattr(torch, "xpu"), getattr(torch, "xpu", None)
    if new is None:
        if had:
            del torch.xpu
    else:
        torch.xpu = new

    def restore():
        if had:
            torch.xpu = real
        elif hasattr(torch, "xpu"):
            del torch.xpu
    return restore


def check_intel_cards(tok, cfg) -> None:
    """Intel cards ("xpu"): autocast, compile tiers, cache emptying and the printed precision.
    No Intel card is needed: torch.autocast(device_type="xpu") can be built on any machine, and
    torch.xpu and the card's bf16 check are faked where the code asks for them."""
    import contextlib
    import inspect
    import io
    from contextlib import nullcontext
    import posttrain.dpo as PD
    import train.trainer as TT

    print("\n[6] _autocast(device, dtype): autocast on an NVIDIA or Intel card, nothing elsewhere")
    for dev in ("cuda", "xpu"):
        for dt in (torch.bfloat16, torch.float16):
            ctx = PD._autocast(dev, dt)
            assert isinstance(ctx, torch.autocast), (dev, dt, type(ctx))
            assert ctx.device == dev and ctx.fast_dtype == dt, (dev, dt, ctx.device, ctx.fast_dtype)
        assert isinstance(PD._autocast(dev, None), nullcontext), f"{dev} with no dtype is plain fp32"
    for dev in ("cpu", "mps"):
        for dt in (torch.bfloat16, torch.float16, None):
            assert isinstance(PD._autocast(dev, dt), nullcontext), (dev, dt)
    labels = {("xpu", torch.bfloat16): "bf16", ("cuda", torch.bfloat16): "bf16",
              ("cuda", torch.float16): "fp16 + loss scaling", ("xpu", torch.float16): "fp16 + loss scaling",
              ("xpu", None): "fp32", ("cuda", None): "fp32", ("cpu", torch.bfloat16): "fp32",
              ("mps", torch.bfloat16): "fp32", ("cpu", None): "fp32"}
    for (dev, dt), want in labels.items():
        assert PD._precision_label(dev, dt) == want, (dev, dt, PD._precision_label(dev, dt), want)
    print("  cuda/xpu -> torch.autocast on that device with that dtype; cpu/mps/None -> no autocast; labels match ✓")

    print("\n[7] every autocast call site hands on its own device")
    src = open(PD.__file__, encoding="utf-8").read()
    assert src.count("torch.autocast(") == 1, "torch.autocast must be built only inside _autocast"
    calls = []

    def recording_autocast(device, dtype):
        calls.append((inspect.stack()[1].function, device, dtype))
        return nullcontext()

    real_ac, real_amp = PD._autocast, PD.amp_dtype
    PD._autocast = recording_autocast
    PD.amp_dtype = lambda precision, device: torch.bfloat16      # as if the card had bf16
    try:
        pol = MaxGPTUltra(cfg)
        dsmall = DPODataset(PREFS[:8], tok, seq_len=24)
        tcfg = {"batch_size": 4, "grad_accum": 1, "total_steps": 2, "warmup_steps": 1, "lr": 1e-4,
                "autosave_minutes": 9999, "log_every": 1000, "precompute_ref": True, "compile": False}
        fresh = os.path.join(OUT + "_sites", "ref_fresh.npz")
        if os.path.exists(fresh):                   # no cache from an earlier run, so the reference really runs
            os.remove(fresh)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tr = PD.DPOTrainer(pol, copy.deepcopy(pol), dsmall, tcfg, device="cpu", out_dir=OUT + "_sites",
                               ref_cache=fresh)
        # a bf16 dtype on the CPU is not used (no autocast there), so the start-up line must say fp32
        assert "[dpo] precision=fp32 " in buf.getvalue(), buf.getvalue()
        tr._ddp = True                              # also walk the DDP grad-binding forward in step_once
        tr.step_once()
    finally:
        PD._autocast, PD.amp_dtype = real_ac, real_amp
    sites = {c[0] for c in calls}
    assert sites == {"precompute_ref", "_dpo_forward", "step_once"}, sites
    assert all(d == "cpu" and dt == torch.bfloat16 for _, d, dt in calls), calls
    print(f"  {len(calls)} calls from {sorted(sites)}, every one with device='cpu' and the trainer's dtype ✓")

    print("\n[8] compile gate and tiers: Intel cards compile, never with CUDA graphs")
    T = PD._compile_tiers
    script_modes = ["max-autotune", "default"]          # scripts/dpo.py's default and configs/ultra.yaml's list
    assert T({"compile": True, "compile_modes": script_modes}, "xpu") == ["default"]
    assert T({"compile": True}, "xpu") == ["default"]
    assert T({"compile": True, "compile_modes": ["max-autotune-no-cudagraphs", "default"]}, "xpu") == \
        ["max-autotune-no-cudagraphs", "default"], "a no-CUDA-graph mode the config asks for is kept"
    assert T({"compile": True, "compile_modes": ["reduce-overhead"]}, "xpu") == ["default"]
    assert T({"compile": True, "compile_modes": []}, "xpu") == []
    assert T({"compile": False, "compile_modes": script_modes}, "xpu") == [], "compile: false switches it off"
    assert T({"compile": True, "compile_modes": script_modes}, "cuda") == script_modes
    assert T({"compile": True}, "cuda") == ["max-autotune", "default"]
    assert T({"compile": True, "compile_modes": ["reduce-overhead", "default"]}, "cuda") == ["reduce-overhead", "default"]
    assert T({"compile": False}, "cuda") == []
    for dev in ("cpu", "mps"):
        assert T({"compile": True, "compile_modes": script_modes}, dev) == [], dev
    from model import load_yaml
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pvc = (load_yaml(os.path.join(root, "configs", "ultra_pvc.yaml")).get("posttrain") or {}).get("dpo") or {}
    assert T({"compile": pvc.get("compile", True), "compile_modes": pvc.get("compile_modes", script_modes)}, "xpu") == ["default"]
    # the trainer itself, built for an Intel card (the model stays on the CPU; no forward runs)
    real_bf16 = TT.xpu_has_bf16
    try:
        for has_bf16, want_dt, want_label in ((True, torch.bfloat16, "bf16"), (False, None, "fp32")):
            for compile_on in (True, False):
                TT.xpu_has_bf16 = lambda h=has_bf16: h
                pol = MaxGPTUltra(cfg)
                ref_m = copy.deepcopy(pol)
                pol.to = lambda *a, _m=pol, **k: _m
                ref_m.to = lambda *a, _m=ref_m, **k: _m
                tcfg = {"batch_size": 4, "total_steps": 2, "autosave_minutes": 9999, "precompute_ref": False,
                        "precision": "auto", "compile": compile_on, "compile_modes": script_modes}
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    tr = PD.DPOTrainer(pol, ref_m, DPODataset(PREFS[:4], tok, seq_len=24), tcfg,
                                       device="xpu", out_dir=OUT + "_xpu")
                out = buf.getvalue()
                assert tr.amp_dtype == want_dt, (has_bf16, tr.amp_dtype)
                assert f"[dpo] precision={want_label} " in out, out
                assert tr._compile_modes == (["default"] if compile_on else []), tr._compile_modes
                assert (tr.fwd is not tr.net) == compile_on, "compiled forward when compile is on, eager when off"
                if compile_on:
                    assert "torch.compile(mode=default)" in out, out
    finally:
        TT.xpu_has_bf16 = real_bf16
    print("  xpu: [max-autotune, default] -> [default]; compile: false -> eager; cuda/cpu/mps as before;"
          " DPOTrainer on xpu prints precision=bf16 (fp32 without bf16) ✓")

    print("\n[9] dropping the reference empties the Intel card's cache")
    def dropper(device):
        t = PD.DPOTrainer.__new__(PD.DPOTrainer)
        t.device, t.ref = device, object()
        return t
    for dev, want in (("xpu", 1), ("cpu", 0), ("mps", 0)):
        fake = _FakeXpu()
        restore = _swap_xpu(fake)
        try:
            t = dropper(dev)
            t._drop_ref()
        finally:
            restore()
        assert t.ref is None and fake.emptied == want, (dev, fake.emptied, want)
    for new in (_FakeXpu(with_empty_cache=False), None):          # a torch.xpu without empty_cache, or none at all
        restore = _swap_xpu(new)
        try:
            t = dropper("xpu")
            t._drop_ref()
        finally:
            restore()
        assert t.ref is None
    fake, emptied_cuda = _FakeXpu(), []
    restore, real_ec = _swap_xpu(fake), torch.cuda.empty_cache
    torch.cuda.empty_cache = lambda: emptied_cuda.append(1)
    try:
        dropper("cuda")._drop_ref()
    finally:
        torch.cuda.empty_cache = real_ec
        restore()
    assert emptied_cuda == [1] and fake.emptied == 0, (emptied_cuda, fake.emptied)
    print("  xpu empties torch.xpu once; cpu/mps do not; no empty_cache or no torch.xpu is fine; cuda empties CUDA only ✓")


if __name__ == "__main__":
    main()
