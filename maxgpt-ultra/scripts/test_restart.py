"""Tests for the November 2026 restart features (docs/research_2026-11-18_restart.md).

fp32 attention per layer, attention-logit telemetry, Peri-LN, the ReLU-squared MLP, embedding
weight decay, the linear decay shape, milestone and decay-start checkpoints, the DONE marker, and
the gradient watch. CPU only, tiny models.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_restart.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/

import torch

import model.model as MM
from model import ModelConfig, MaxGPTUltra
from tokenizer.tokenizer import train_tokenizer, UltraTokenizer
from data.prepare import tokenize_to_shards
from data.loader import PackedShardDataset
from train.schedule import wsd_lr
from train.trainer import Trainer, make_optimizer
from train.gradwatch import GradWatch

TOK = "/tmp/maxgpt_ultra_restart_tok.json"
SHARDS = "/tmp/maxgpt_ultra_restart_shards"
OUT = "/tmp/maxgpt_ultra_restart_run"
DOCS = ["the quick brown fox jumps over the lazy dog near the quiet river bank",
        "a small model learns to predict the next token from the tokens before it",
        "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
        "seven times eight is fifty six and nine times nine is eighty one"] * 80


def small(**kw):
    base = dict(vocab_size=300, d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, mlp_hidden=128, seq_len=16)
    base.update(kw)
    return ModelConfig(**base)


def main() -> None:
    print("=" * 72)
    print("MaxGPT-Ultra restart-feature tests")
    print("=" * 72)
    torch.manual_seed(0)
    x = torch.randint(0, 300, (2, 16))

    print("\n[1] fp32 attention switch: only the listed layers leave bf16, results unchanged in fp32, mask honored")
    m_sw = MaxGPTUltra(small(attn_fp32_layers=(1,)))
    m_plain = MaxGPTUltra(small())
    m_plain.load_state_dict(m_sw.state_dict())
    with torch.no_grad():
        assert torch.equal(m_sw(x)[0], m_plain(x)[0]), "in plain fp32 the switch must not change anything"
    seen, real = [], MM.F.scaled_dot_product_attention

    def autocast_on() -> bool:
        try:
            return bool(torch.is_autocast_enabled("cpu"))
        except TypeError:                             # older torch
            return bool(torch.is_autocast_cpu_enabled())

    def spy(q, k, v, **kw):                       # record how attention was called, then run it in fp32
        seen.append((autocast_on(), {q.dtype, k.dtype, v.dtype} == {torch.float32}))
        return real(q.float(), k.float(), v.float(), **kw).to(v.dtype)

    MM.F.scaled_dot_product_attention = spy
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            m_sw(x)
    finally:
        MM.F.scaled_dot_product_attention = real
    # layers 0 and 2: called with autocast on (the fused kernel then runs in bf16);
    # layer 1: autocast switched off around the call and every input already fp32
    assert [a for a, _ in seen] == [True, False, True] and seen[1][1], seen
    m_all = MaxGPTUltra(small(attn_fp32_layers=(0, 1, 2)))
    m_all.doc_mask, m_all.doc_sep_id = True, 7
    xa = x.clone(); xa[0, 5] = 7                  # a document separator at position 5 of row 0
    xb = xa.clone(); xb[0, :5] = (xb[0, :5] + 11) % 300; xb[0, :5][xb[0, :5] == 7] = 8   # rewrite document A only
    with torch.no_grad():
        assert torch.equal(m_all(xa)[0][0, 6:], m_all(xb)[0][0, 6:]), "the fp32 path ignored the document mask"
    print(f"  autocast active at the attention call, per layer: {[a for a, _ in seen]}; layer 1 gets fp32 inputs ✓")

    print("\n[2] attention-logit telemetry: the causal maximum, computed from the model's own queries and keys")
    att = MaxGPTUltra(small(qk_norm=False)).blocks[0].attn
    full = MaxGPTUltra(small(qk_norm=False))
    cos, sin = full.rope_cos[:16], full.rope_sin[:16]
    found = None
    for seed in range(60):                        # a fixture where the largest score is one causal attention never sees
        g = torch.Generator().manual_seed(seed)
        h = torch.randn(1, 16, 64, generator=g)
        with torch.no_grad():
            q, k = att._qk(h, cos, sin)
            s = (q @ MM.repeat_kv(k, att.n_rep).transpose(-1, -2)).abs() / (att.head_dim ** 0.5)
        causal = torch.ones(16, 16, dtype=torch.bool).tril()
        cmax, umax = float(s.masked_fill(~causal, 0).max()), float(s.max())
        if umax > 1.05 * cmax:
            found = (h, cmax, umax)
            break
    assert found, "no fixture with a non-causal maximum found"
    h, cmax, umax = found
    got = att.max_logit(h, cos, sin)
    assert abs(got - cmax) < 1e-5 and got < umax, (got, cmax, umax)
    with torch.no_grad():
        base_no = att.max_logit(h, cos, sin)
        att.q_proj.weight.mul_(5.0)
        assert abs(att.max_logit(h, cos, sin) - 5 * base_no) < 1e-3 * base_no, "without QK-norm the score scales with the weights"
    att_n = MaxGPTUltra(small()).blocks[0].attn           # with QK-norm the score ignores the weight scale
    with torch.no_grad():
        b1 = att_n.max_logit(h, cos, sin)
        att_n.q_proj.weight.mul_(5.0)
        assert abs(att_n.max_logit(h, cos, sin) - b1) < 1e-2 * b1, "QK-norm must bound the score (5x weights, under 1% change)"
    print(f"  causal max {cmax:.3f} reported (the unmasked max was {umax:.3f}); QK-norm makes it scale-free ✓")

    print("\n[3] Peri-LN: a norm on every sublayer output and on the embeddings, same answers with the cache")
    cfg_p = small(peri_ln=True, mlp="relu2", mlp_hidden=192)
    m_p = MaxGPTUltra(cfg_p)
    m_0 = MaxGPTUltra(small(mlp="relu2", mlp_hidden=192))
    n_p, n_0 = sum(p.numel() for p in m_p.parameters()), sum(p.numel() for p in m_0.parameters())
    assert n_p - n_0 == 2 * 3 * 64 + 64, (n_p, n_0)
    rms, hooks = [], []
    for b in m_p.blocks:
        for norm in (b.attn_out_norm, b.mlp_out_norm):
            hooks.append(norm.register_forward_hook(lambda mod, i, o: rms.append(float(o.pow(2).mean(-1).sqrt().mean()))))
    emb_calls = []
    hooks.append(m_p.emb_norm.register_forward_hook(lambda mod, i, o: emb_calls.append(1)))
    with torch.no_grad():
        full_logits = m_p(x)[0]
    for hk in hooks:
        hk.remove()
    # 6 calls (attention and MLP output in each of 3 blocks). At init the scaled-down output projections
    # make the sublayer outputs tiny, so the norm's epsilon keeps their RMS a little under 1; a normal-sized
    # input comes out at exactly unit RMS.
    assert len(rms) == 6 and all(0.5 < r <= 1.0 + 1e-3 for r in rms), rms
    assert len(emb_calls) == 1
    with torch.no_grad():
        unit = m_p.blocks[0].mlp_out_norm(3.0 * torch.randn(2, 5, 64))
    assert abs(float(unit.pow(2).mean(-1).sqrt().mean()) - 1.0) < 1e-3
    with torch.no_grad():
        pre, cache = m_p(x[:, :10], use_cache=True)
        nxt, _ = m_p(x[:, 10:11], past=cache, use_cache=True)
    assert torch.allclose(pre, full_logits[:, :10], atol=1e-4) and torch.allclose(nxt[:, 0], full_logits[:, 10], atol=1e-4)
    print(f"  +{n_p - n_0} parameters; 6 sublayer outputs normalized (RMS {min(rms):.2f} to {max(rms):.2f} at init); cached decoding matches the full pass ✓")

    print("\n[4] ReLU-squared MLP: two matrices, relu(x)^2, selectable from the YAML")
    mlp = m_p.blocks[0].mlp
    assert isinstance(mlp, MM.ReLU2MLP) and sum(p.numel() for p in mlp.parameters()) == 2 * 64 * 192
    hh = torch.randn(2, 5, 64)
    with torch.no_grad():
        assert torch.allclose(mlp(hh), mlp.down_proj(torch.relu(mlp.up_proj(hh)) ** 2), atol=1e-6)
        assert not torch.allclose(mlp(hh), mlp.down_proj(torch.relu(mlp.up_proj(hh))), atol=1e-4), "sanity: the square matters"
    d = tempfile.mkdtemp(prefix="mgu_cfg_")
    with open(os.path.join(d, "r.yaml"), "w") as f:
        f.write("model:\n  d_model: 64\n  n_heads: 4\n  n_kv_heads: 2\n  mlp: relu2\n  mlp_hidden: 192\n  peri_ln: true\n  attn_fp32_layers: [0, 2]\n")
    c = ModelConfig.from_yaml(os.path.join(d, "r.yaml"))
    assert c.mlp == "relu2" and c.peri_ln is True and c.attn_fp32_layers == (0, 2), c
    with open(os.path.join(d, "bad.yaml"), "w") as f:
        f.write("model:\n  mlp: gelu\n")
    try:
        ModelConfig.from_yaml(os.path.join(d, "bad.yaml")); raise SystemExit("an unknown mlp must be rejected")
    except AssertionError:
        pass
    assert isinstance(MaxGPTUltra(small()).blocks[0].mlp, MM.SwiGLU), "the default stays SwiGLU"
    print("  output matches down(relu(up(x))^2); YAML selects it; unknown names are rejected ✓")

    print("\n[5] embedding weight decay: its own setting, for AdamW and for NorMuon")
    for kind in ("adamw", "normuon"):
        shrink = {}
        for embed_wd in (None, 0.0):
            mm = MaxGPTUltra(small())
            opt = make_optimizer(mm, 1e-2, (0.9, 0.95), 0.1, kind=kind, embed_wd=embed_wd)
            eg = [g for g in opt.param_groups if any(p is mm.tok_emb.weight for p in g["params"])]
            assert len(eg) == 1 and eg[0]["weight_decay"] == (0.1 if embed_wd is None else 0.0), (kind, embed_wd, eg[0]["weight_decay"])
            assert all(g["weight_decay"] == 0.1 for g in opt.param_groups
                       if any(p.dim() >= 2 and p is not mm.tok_emb.weight for p in g["params"])), "hidden matrices keep their decay"
            before = float(mm.tok_emb.weight.norm())
            for p in mm.parameters():
                p.grad = torch.zeros_like(p)      # no gradient: any change to the embedding is weight decay
            opt.step()
            shrink[embed_wd] = before - float(mm.tok_emb.weight.norm())
        assert shrink[None] > 1e-6 and abs(shrink[0.0]) < 1e-9, (kind, shrink)
    print("  default decays the embedding; embed_weight_decay 0 leaves it untouched; hidden matrices unaffected ✓")

    print("\n[6] linear decay shape")
    kw = dict(total_steps=1000, warmup_steps=10, decay_frac=0.2, max_lr=1.0)
    assert abs(wsd_lr(799, **kw, decay_shape="linear") - 1.0) < 1e-9 and abs(wsd_lr(850, **kw, decay_shape="linear") - 0.75) < 1e-9
    assert abs(wsd_lr(900, **kw, decay_shape="linear") - 0.5) < 1e-9 and wsd_lr(999, **kw, decay_shape="linear") < 0.006
    print("  1.0 until the decay starts, 0.75 a quarter in, 0.5 halfway, about 0 at the end ✓")

    print("\n[7] permanent checkpoints (milestones, decay start) survive pruning; DONE only at the true end")
    train_tokenizer(iter(DOCS), vocab_size=600, out_path=TOK)
    tok = UltraTokenizer(TOK)
    shutil.rmtree(SHARDS, ignore_errors=True)
    tokenize_to_shards(DOCS, tok, SHARDS, shard_size=2048)
    cfg7 = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, mlp_hidden=128, seq_len=16)
    tps = 4 * 1 * 16
    tcfg = {"micro_batch": 4, "grad_accum": 1, "total_tokens": tps * 20, "warmup_tokens": tps * 2, "lr": 1e-3,
            "decay_frac": 0.2, "decay_shape": "linear", "z_loss": 0.0, "autosave_minutes": 9999, "log_every": 1,
            "keep_last_k": 1, "milestone_tokens": tps * 5, "decay_weights_every": 0}
    shutil.rmtree(OUT, ignore_errors=True)
    t7 = Trainer(MaxGPTUltra(cfg7), PackedShardDataset(SHARDS, 16), tcfg, device="cpu", out_dir=OUT, seed=0)
    assert t7.decay_start_step == 16 and t7.milestone_steps == 5
    t7.train(max_steps=12)
    ck = os.path.join(OUT, "checkpoints")
    names = lambda: sorted(os.path.basename(p) for p in glob.glob(os.path.join(ck, "*.pt")))
    assert not os.path.exists(os.path.join(OUT, "DONE")), "DONE must not appear when the run merely stopped early"
    assert "milestone_00000005.pt" in names() and "milestone_00000010.pt" in names(), names()
    assert len([n for n in names() if n.startswith("ckpt_")]) == 1, names()
    t7.train()
    done = json.load(open(os.path.join(OUT, "DONE")))
    assert done == {"step": 20, "total_steps": 20}, done
    for n in ("milestone_00000015.pt", "milestone_00000020.pt", "decay_start.pt"):
        assert n in names(), (n, names())
    assert int(torch.load(os.path.join(ck, "decay_start.pt"), map_location="cpu", weights_only=False)["step"]) == 16
    assert int(torch.load(os.path.join(ck, "milestone_00000005.pt"), map_location="cpu", weights_only=False)["step"]) == 5
    print(f"  kept: {[n for n in names() if not n.startswith('ckpt_')]}; one rolling checkpoint; DONE = {done} ✓")

    print("\n[8] gradient watch: steady is quiet, a sustained rise alerts once, a slow rise is still caught, a huge one halts")
    gw = GradWatch(window=100, min_baseline=20, alert_patience=5, halt_patience=30)
    g0 = torch.Generator().manual_seed(0)
    assert all(gw.feed(1.0 + 0.1 * float(torch.rand((), generator=g0))) is None for _ in range(300)), "steady norms must stay quiet"
    assert all(gw.feed(50.0) is None for _ in range(4)), "a spike shorter than the patience is not an alert"
    assert gw.feed(1.0) is None
    out = [gw.feed(20.0) for _ in range(12)]
    assert out.count("alert") == 1 and out.index("alert") == 4 and out.count("halt") == 0, out
    assert gw.feed(1.0) is None and [gw.feed(20.0) for _ in range(5)][-1] == "alert", "the alert re-arms after the norm recovers"
    slow = GradWatch(window=100, min_baseline=20, alert_patience=5, halt_factor=0)
    for _ in range(30):
        slow.feed(1.0)
    g, fired = 1.0, None
    for i in range(400):                           # 3% a step: any moving median keeps up with this
        g *= 1.03
        if slow.feed(g) == "alert":
            fired = (i, g)
            break
    assert fired and 10.0 < fired[1] < 14.0, f"a slow rise must alert soon after 10x the floor, got {fired}"
    big = GradWatch(window=100, min_baseline=20, alert_patience=5, halt_patience=30)
    for _ in range(30):
        big.feed(1.0)
    res = [big.feed(500.0) for _ in range(40)]
    assert res.count("halt") == 1 and res.index("halt") == 29 and res.count("alert") == 1, res
    mp = os.path.join(d, "metrics.jsonl")
    with open(mp, "w") as f:
        for i in range(120):
            f.write(json.dumps({"step": i, "loss": 2.0, "grad_norm": 0.5}) + "\n")
        f.write(json.dumps({"step": 120, "event": "eval", "grad_norm": 99.0}) + "\n")
        f.write(json.dumps({"step": 121, "loss": 9.0, "grad_norm": 77.0, "diverged": True}) + "\n")
    seeded = GradWatch(alert_patience=3)
    assert seeded.seed_from_metrics(mp) == 120 and abs(seeded.floor - 0.5) < 1e-9
    assert [seeded.feed(40.0) for _ in range(3)][-1] == "alert", "a restarted run must judge against the earlier level at once"
    print(f"  quiet when steady; alert at the 5th high step; slow rise caught at {fired[1]:.1f}x; halt at the 30th; reseeds from metrics ✓")

    print("\n[9] a halt stops the run cleanly and leaves GRAD_HALT for the job chain")
    out9 = OUT + "_halt"
    shutil.rmtree(out9, ignore_errors=True)
    tcfg9 = {**tcfg, "total_tokens": tps * 120, "milestone_tokens": 0, "grad_alert_patience": 3, "grad_halt_patience": 6}
    t9 = Trainer(MaxGPTUltra(cfg7), PackedShardDataset(SHARDS, 16), tcfg9, device="cpu", out_dir=out9, seed=0)
    real_step = t9.train_step

    def fake_step():                                # the gradient norm explodes from step 70 on
        rec = real_step()
        if rec["step"] >= 70:
            rec["grad_norm"] = 1e6
        return rec

    t9.train_step = fake_step
    t9.train()
    assert os.path.exists(os.path.join(out9, "GRAD_HALT")) and not os.path.exists(os.path.join(out9, "DONE"))
    assert 70 <= t9.step < 90, f"the run should stop a few steps after the blow-up, stopped at {t9.step}"
    events = [json.loads(l).get("event") for l in open(os.path.join(out9, "metrics.jsonl"))]
    assert "grad_alert" in events and "grad_halt" in events and events.index("grad_alert") < events.index("grad_halt")
    print(f"  stopped at step {t9.step} of 120 with grad_alert then grad_halt logged; GRAD_HALT written, no DONE ✓")

    print("\n[10] the decay phase never starts without its data: missing anneal shards stop the run there")
    out10 = OUT + "_noanneal"
    shutil.rmtree(out10, ignore_errors=True)
    tcfg10 = {**tcfg, "milestone_tokens": 0, "anneal": {"shards": "/tmp/maxgpt_no_such_anneal_shards", "frac": 0.4}}
    t10 = Trainer(MaxGPTUltra(cfg7), PackedShardDataset(SHARDS, 16), tcfg10, device="cpu", out_dir=out10, seed=0)
    t10.train()
    assert t10.step == t10.decay_start_step == 16, (t10.step, t10.decay_start_step)
    assert os.path.exists(os.path.join(out10, "ANNEAL_MISSING")) and not os.path.exists(os.path.join(out10, "DONE"))
    assert json.load(open(os.path.join(out10, "ANNEAL_MISSING")))["step"] == 16
    out10b = OUT + "_optanneal"
    shutil.rmtree(out10b, ignore_errors=True)
    tcfg10b = {**tcfg10, "anneal": {**tcfg10["anneal"], "optional": True}}
    t10b = Trainer(MaxGPTUltra(cfg7), PackedShardDataset(SHARDS, 16), tcfg10b, device="cpu", out_dir=out10b, seed=0)
    t10b.train()
    assert t10b.step == 20 and os.path.exists(os.path.join(out10b, "DONE")) and not os.path.exists(os.path.join(out10b, "ANNEAL_MISSING"))
    print("  stopped at step 16 of 20 with ANNEAL_MISSING and no DONE; anneal.optional lets a run finish without it ✓")

    print("\n[11] --anneal-data: the job script says where the decay-phase shards are, the config only that they are used")
    from scripts.train import with_anneal_data
    t11 = {"lr": 1.0, "anneal": {"shards": "data/shards_anneal", "frac": 0.4}}
    moved = with_anneal_data(t11, "/big/shards_anneal")
    assert moved["anneal"] == {"shards": "/big/shards_anneal", "frac": 0.4} and moved["lr"] == 1.0
    assert t11["anneal"]["shards"] == "data/shards_anneal", "the loaded config must not be edited in place"
    assert with_anneal_data(t11, None) == t11
    assert with_anneal_data({"lr": 1.0}, "/big/shards_anneal") == {"lr": 1.0}, "the flag must not switch annealing on"
    anneal11 = SHARDS + "_anneal"
    shutil.rmtree(anneal11, ignore_errors=True)
    tokenize_to_shards(DOCS[::-1], tok, anneal11, shard_size=2048)
    cfg11 = os.path.join(d, "tiny_anneal.yaml")          # JSON is valid YAML
    with open(cfg11, "w") as f:
        json.dump({"model": {"vocab_size": tok.vocab_size, "d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
                             "mlp_hidden": 128, "seq_len": 16},
                   "train": {**tcfg, "milestone_tokens": 0, "compile": False,
                             "anneal": {"shards": "/tmp/maxgpt_no_such_anneal_shards", "frac": 0.4, "ramp_tokens": tps * 2}}}, f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def launch(out, *extra):                              # the real entry point, as the job script runs it
        shutil.rmtree(out, ignore_errors=True)
        r = subprocess.run([sys.executable, os.path.join(root, "scripts", "train.py"), "--config", cfg11, "--data", SHARDS,
                            "--out", out, "--device", "cpu", *extra], cwd=root, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
        rows = [json.loads(l) for l in open(os.path.join(out, "metrics.jsonl"))]
        return r.stdout, max((x.get("anneal_frac", 0.0) for x in rows), default=0.0)

    out11 = OUT + "_cli_moved"
    text, top = launch(out11, "--anneal-data", anneal11)
    assert os.path.exists(os.path.join(out11, "DONE")) and not os.path.exists(os.path.join(out11, "ANNEAL_MISSING")), text[-1500:]
    assert f"annealing: {anneal11}" in text and abs(top - 0.4) < 1e-9, (top, text[-1500:])
    out11b = OUT + "_cli_config_path"
    text, top = launch(out11b)
    assert os.path.exists(os.path.join(out11b, "ANNEAL_MISSING")) and not os.path.exists(os.path.join(out11b, "DONE")), text[-1500:]
    assert top == 0.0 and json.load(open(os.path.join(out11b, "ANNEAL_MISSING")))["shards"] == "/tmp/maxgpt_no_such_anneal_shards"
    print("  with the flag the run blends the moved shards at 40% and finishes; without it the config's missing path stops it ✓")

    print("\n[12] a pause on purpose: an absolute step, a PAUSED marker, and the same run continues later bit for bit")

    def make(out, cfg=None, wipe=False):
        if wipe:
            shutil.rmtree(out, ignore_errors=True)
        torch.manual_seed(0)                              # the same initial weights for every fresh run
        return Trainer(MaxGPTUltra(cfg7), PackedShardDataset(SHARDS, 16), cfg or tcfg, device="cpu", out_dir=out, seed=0)

    ref12 = make(OUT + "_ref", wipe=True)
    ref12.train()                                         # 20 steps, never interrupted
    ref_w = {k: v.clone() for k, v in ref12.model.state_dict().items()}
    out12 = OUT + "_pause"
    p12 = make(out12, wipe=True)
    p12.train(pause_at_step=10)
    paused = json.load(open(os.path.join(out12, "PAUSED")))
    assert p12.step == 10 and paused == {"step": 10, "pause_at_step": 10, "total_steps": 20}, (p12.step, paused)
    assert not os.path.exists(os.path.join(out12, "DONE"))
    ms12 = os.path.join(out12, "checkpoints", "milestone_00000010.pt")
    assert os.path.exists(ms12), "the pause step is a milestone here, so its permanent checkpoint must exist"
    for stale in (10, 7):                                 # the same pause again, or one already behind us: no more steps
        again = make(out12)
        assert again.resume_if_available() and again.step == 10
        again.train(pause_at_step=stale)
        assert again.step == 10, f"a restart with pause_at_step={stale} trained on to step {again.step}"
    part = make(out12)                                    # a pause is absolute, not "N more steps"
    assert part.resume_if_available()
    part.train(pause_at_step=13)
    assert part.step == 13 and json.load(open(os.path.join(out12, "PAUSED")))["step"] == 13
    os.remove(os.path.join(out12, "PAUSED"))
    rest = make(out12)
    assert rest.resume_if_available() and rest.step == 13
    rest.train()
    assert rest.step == 20 and os.path.exists(os.path.join(out12, "DONE")) and not os.path.exists(os.path.join(out12, "PAUSED"))
    worst = max(float((rest.model.state_dict()[k] - v).abs().max()) for k, v in ref_w.items())
    assert worst == 0.0, f"pausing and continuing changed the model (largest weight difference {worst:g})"
    cli12 = OUT + "_cli_pause"                              # and through the real entry point, as the job script calls it
    launch(cli12, "--anneal-data", anneal11, "--pause-at-step", "6")
    assert json.load(open(os.path.join(cli12, "PAUSED")))["step"] == 6 and not os.path.exists(os.path.join(cli12, "DONE"))
    print("  stopped at step 10, then 13, each with PAUSED; restarts with a stale pause did nothing; continued to 20 identical to an uninterrupted run ✓")

    print("\n[13] the demo branch: a real copy gets its own decay, and the main run's checkpoint is never touched")
    from scripts.branch_run import branch, check_branch, seal, sha256_file
    mcfg13 = dict(vars(cfg7))
    tb13 = {**tcfg, "total_tokens": tps * 14, "decay_frac": 0.25, "milestone_tokens": 0, "keep_decay_start": False}
    assert check_branch(10, mcfg13, tcfg, mcfg13, tb13)["decay_start_step"] == 10

    def refuses(fn, kind, needle):
        try:
            fn()
        except kind as e:
            assert needle in str(e), (needle, str(e))
            return True
        return False

    assert refuses(lambda: check_branch(10, mcfg13, tcfg, mcfg13, {**tb13, "total_tokens": tps * 20, "decay_frac": 0.2}),
                   ValueError, "must be equal"), "a branch whose decay starts elsewhere must be refused"
    assert refuses(lambda: check_branch(10, mcfg13, tcfg, mcfg13, {**tb13, "grad_accum": 2}), ValueError, "tokens per step differ")
    assert refuses(lambda: check_branch(10, mcfg13, tcfg, {**mcfg13, "n_layers": 3}, tb13), ValueError, "different model")
    assert refuses(lambda: check_branch(10, mcfg13, tcfg, mcfg13, {**tb13, "lr": 2e-3}), ValueError, "train.lr differs")
    assert refuses(lambda: check_branch(18, mcfg13, tcfg, mcfg13, {**tb13, "total_tokens": tps * 24}), ValueError, "already inside")
    main_files = sorted(os.listdir(os.path.join(out12, "checkpoints")))
    before13 = sha256_file(ms12)
    out13 = OUT + "_branch"
    shutil.rmtree(out13, ignore_errors=True)
    info13 = branch(ms12, out13, mcfg13, tb13, "tiny")
    copy13 = os.path.join(out13, "checkpoints", "ckpt_00000010.pt")
    assert os.stat(copy13).st_ino != os.stat(ms12).st_ino, "the branch must be a real copy, not another name for the same file"
    assert info13["source_sha256"] == before13 and info13["source_step"] == 10 and info13["decay_steps"] == 4, info13
    assert json.load(open(os.path.join(out13, "checkpoints", "latest.json"))) == {"path": "ckpt_00000010.pt", "step": 10}
    assert not os.access(ms12, os.W_OK), "the source checkpoint should be sealed read-only"
    rows13 = [json.loads(l) for l in open(os.path.join(out13, "metrics.jsonl"))]
    assert rows13 and max(r["step"] for r in rows13) == 10, "the branch's history must stop at the branch point"
    assert max(json.loads(l)["step"] for l in open(os.path.join(out12, "metrics.jsonl"))) == 20      # the main run had gone on
    b13 = make(out13, cfg=tb13)
    assert b13.resume_if_available() and b13.step == 10 and b13.decay_start_step == 10 and b13.total_steps == 14
    b13.train()
    assert b13.step == 14 and os.path.exists(os.path.join(out13, "DONE"))
    lrs13 = [r["lr"] for r in (json.loads(l) for l in open(os.path.join(out13, "metrics.jsonl")))
             if r.get("step", 0) > 10 and "lr" in r and not r.get("event")]
    # the first branch step runs at the main run's rate (no jump at the branch point), then it only falls
    assert len(lrs13) == 4 and abs(lrs13[0] - 1e-3) < 1e-12 and abs(lrs13[-1] - 1e-3 / 3) < 1e-12, lrs13
    assert all(a >= b for a, b in zip(lrs13, lrs13[1:])) and lrs13[-1] < lrs13[-2] < lrs13[0], f"not a decay: {lrs13}"
    assert sha256_file(ms12) == before13 == seal(ms12), "the main run's checkpoint changed"
    assert sorted(os.listdir(os.path.join(out12, "checkpoints"))) == sorted(main_files + ["milestone_00000010.pt.sha256"])
    assert refuses(lambda: branch(ms12, out13, mcfg13, tb13), FileExistsError, "already holds a run")
    assert refuses(lambda: branch(ms12, os.path.join(out12, "side"), mcfg13, tb13), ValueError, "outside the run")
    hurt = os.path.join(d, "hurt.pt")
    shutil.copyfile(ms12, hurt)
    shutil.copyfile(ms12 + ".sha256", hurt + ".sha256")
    with open(hurt, "r+b") as f:
        f.seek(os.path.getsize(hurt) // 2)
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 0xFF]))
    assert refuses(lambda: seal(hurt), RuntimeError, "CHANGED"), "a checkpoint that changed after sealing must be caught"
    print(f"  branched at step 10, decayed 1e-3 to {lrs13[-1]:g} over 4 steps and finished; source hash unchanged, sealed, never rewritten ✓")

    print("\n[14] whole-run weight snapshots, and averaging them into one model")
    from scripts.merge_weights import snapshots, pick, merge_weights_for, merge
    out14 = OUT + "_snap"
    snap_cfg = {**tcfg, "weights_every": 2, "weights_keep": 5, "decay_weights_every": 0, "milestone_tokens": 0}
    make(out14, cfg=snap_cfg, wipe=True).train(pause_at_step=12)
    snaps14 = snapshots(out14)
    assert [s for s, _ in snaps14] == [4, 6, 8, 10, 12], f"every 2nd step, the last 5 kept: {[s for s, _ in snaps14]}"
    quiet14 = OUT + "_nosnap"
    make(quiet14, cfg={**snap_cfg, "weights_every": 0}, wipe=True).train(pause_at_step=12)
    assert snapshots(quiet14) == [], "no snapshots unless asked for"
    assert [s for s, _ in pick(snaps14, 12, 6)] == [8, 10, 12] and [s for s, _ in pick(snaps14, 10, 4)] == [8, 10]
    assert merge_weights_for(4) == [0.25] * 4
    w14 = merge_weights_for(4, "1-sqrt")
    assert abs(sum(w14) - 1.0) < 1e-12 and w14[0] > w14[1] > w14[2] > w14[3], w14
    last3 = [p for _, p in snaps14[-3:]]
    sds14 = [torch.load(p, map_location="cpu", weights_only=False)["model"] for p in last3]
    key14 = "tok_emb.weight"
    mean14 = merge(last3, [1 / 3] * 3)
    want14 = (sds14[0][key14].double() + sds14[1][key14].double() + sds14[2][key14].double()) / 3
    assert mean14[key14].dtype == sds14[0][key14].dtype and float((mean14[key14].double() - want14).abs().max()) < 1e-7
    assert not torch.equal(mean14[key14], sds14[2][key14]), "the average must differ from the newest snapshot"
    skew14 = merge(last3, [0.0, 0.0, 1.0])
    assert all(torch.equal(skew14[k], sds14[2][k]) for k in skew14), "all the weight on the newest snapshot must give back that snapshot"
    assert set(mean14) == set(sds14[0]) and MaxGPTUltra(cfg7).load_state_dict(mean14) is not None

    def cli14(*args):
        return subprocess.run([sys.executable, os.path.join(root, "scripts", "merge_weights.py"), "--run", out14, "--upto", "12", *args],
                              cwd=root, capture_output=True, text=True, timeout=300)

    m14 = os.path.join(d, "merged14.pt")
    r14 = cli14("--window-steps", "6", "--min-count", "3", "--out", m14)
    assert r14.returncode == 0, r14.stdout + r14.stderr
    file14 = torch.load(m14, map_location="cpu", weights_only=False)
    assert file14["merged_from"] == [8, 10, 12] and file14["step"] == 12 and torch.equal(file14["model"][key14], mean14[key14])
    r14 = cli14("--window-steps", "6", "--out", os.path.join(d, "short14.pt"))
    assert r14.returncode != 0 and "only 3 snapshot" in r14.stdout + r14.stderr and not os.path.exists(os.path.join(d, "short14.pt"))
    r14 = cli14("--window-steps", "6", "--min-count", "3", "--out", os.path.join(out14, "checkpoints", "merged.pt"))
    assert r14.returncode != 0 and "outside the run" in r14.stdout + r14.stderr
    r14 = cli14("--window-steps", "4,10", "--min-count", "2", "--out-dir", os.path.join(d, "many14"))
    assert r14.returncode == 0 and sorted(os.listdir(os.path.join(d, "many14"))) == ["merged_00000004.pt", "merged_00000010.pt"], r14.stdout + r14.stderr
    assert sorted(os.path.basename(p) for _, p in snapshots(out14)) == [f"weights_{s:08d}.pt" for s in (4, 6, 8, 10, 12)], "merging must not touch the run"
    from scripts.eval_loss import score
    from eval.harness import eval_perplexity
    raw14 = os.path.join(d, "untrained14.pt")
    torch.manual_seed(123)
    torch.save({"model": MaxGPTUltra(cfg7).state_dict(), "step": 0}, raw14)
    rows14 = score(cfg11, SHARDS, [raw14, m14, snaps14[-1][1]], "cpu", batches=4, batch_size=4)
    assert [p for _, p in rows14][-1] == raw14 and rows14[0][0] <= rows14[1][0] < rows14[2][0] - 0.05, rows14
    one14 = MaxGPTUltra(cfg7)
    one14.load_state_dict(file14["model"])
    with torch.no_grad():
        direct14 = eval_perplexity(one14, PackedShardDataset(SHARDS, 16), n_batches=4, batch_size=4)["val_loss"]
    assert abs(dict((p, l) for l, p in rows14)[m14] - direct14) < 1e-6, "the comparison script must score the file it was given"
    print(f"  snapshots at steps 4 to 12 (last 5 kept); the mean of 3 matches by hand; refuses too few, refuses to write into the run;"
          f" held-out loss ranks trained ({rows14[0][0]:.3f}) ahead of untrained ({rows14[-1][0]:.3f}) ✓")

    print("\n[15] at a named step the snapshots of that moment are set aside, and outlive the run's own pruning")
    out15 = OUT + "_keep"
    keep_cfg = {**tcfg, "weights_every": 2, "weights_keep": 3, "decay_weights_every": 0, "milestone_tokens": 0,
                "weights_keep_at_steps": [7, 10]}
    make(out15, cfg=keep_cfg, wipe=True).train(pause_at_step=7)
    kept15 = os.path.join(out15, "kept", "step_00000007")
    assert [s for s, _ in snapshots(kept15)] == [2, 4, 6], f"at step 7 the newest three snapshots are 2, 4 and 6: {snapshots(kept15)}"
    assert [s for s, _ in snapshots(out15)] == [2, 4, 6], "setting snapshots aside must leave the run's own in place"
    go15 = make(out15, cfg=keep_cfg)
    assert go15.resume_if_available() and go15.step == 7
    os.remove(os.path.join(out15, "PAUSED"))
    go15.train(pause_at_step=12)
    assert [s for s, _ in snapshots(kept15)] == [2, 4, 6] and [s for s, _ in snapshots(out15)] == [8, 10, 12], "the run's own snapshots have moved on"
    assert [s for s, _ in snapshots(os.path.join(out15, "kept", "step_00000010"))] == [6, 8, 10], \
        "a named step that is itself a snapshot step includes its own snapshot"
    ref15 = OUT + "_keep_ref"
    make(ref15, cfg={**keep_cfg, "weights_keep_at_steps": []}, wipe=True).train(pause_at_step=6)
    a15 = torch.load(os.path.join(kept15, "checkpoints", "weights_00000006.pt"), map_location="cpu", weights_only=False)
    b15 = torch.load(os.path.join(ref15, "checkpoints", "weights_00000006.pt"), map_location="cpu", weights_only=False)
    assert a15["step"] == 6 and all(torch.equal(a15["model"][k], b15["model"][k]) for k in b15["model"]), \
        "the file set aside must be the step-6 model, whole"
    assert not os.path.exists(os.path.join(ref15, "kept")), "nothing is set aside unless a step is named"
    rows15 = [json.loads(l) for l in open(os.path.join(out15, "metrics.jsonl"), encoding="utf-8") if l.strip()]
    assert [(r["step"], r["snapshots"]) for r in rows15 if r.get("event") == "weights_kept"] == [(7, 3), (10, 3)], \
        [r for r in rows15 if r.get("event", "").startswith("weights_")]
    r15 = subprocess.run([sys.executable, os.path.join(root, "scripts", "merge_weights.py"), "--run", kept15, "--upto", "7",
                          "--window-steps", "6", "--min-count", "3", "--out", os.path.join(d, "merged15.pt")],
                         cwd=root, capture_output=True, text=True, timeout=300)
    assert r15.returncode == 0, r15.stdout + r15.stderr
    assert torch.load(os.path.join(d, "merged15.pt"), map_location="cpu", weights_only=False)["merged_from"] == [2, 4, 6]
    more15 = make(out15, cfg=keep_cfg)                    # the run goes on: what was set aside stays as it was
    assert more15.resume_if_available() and more15.step == 12
    os.remove(os.path.join(out15, "PAUSED"))
    more15.train(pause_at_step=16)
    assert [s for s, _ in snapshots(kept15)] == [2, 4, 6] and [s for s, _ in snapshots(out15)] == [12, 14, 16]
    out15b = OUT + "_keep_blocked"                        # the folder cannot be made: training must not care
    shutil.rmtree(out15b, ignore_errors=True)
    os.makedirs(out15b)
    open(os.path.join(out15b, "kept"), "w").close()
    t15b = make(out15b, cfg=keep_cfg)
    t15b.train(pause_at_step=10)
    rows15b = [json.loads(l) for l in open(os.path.join(out15b, "metrics.jsonl"), encoding="utf-8") if l.strip()]
    assert t15b.step == 10 and [r["step"] for r in rows15b if r.get("event") == "weights_keep_failed"] == [7, 10], \
        "a failure to set snapshots aside is logged each time and the run goes on"
    print("  snapshots 2, 4, 6 set aside at step 7 and still there at step 16; the averaging script reads them; a blocked folder does not stop the run ✓")

    print("\n[16] with weights_archive every snapshot gets a second name beside the run before the run prunes it")
    out16 = OUT + "_arch"
    arch16 = out16 + "_archive"
    shutil.rmtree(arch16, ignore_errors=True)
    arch_cfg = {**tcfg, "weights_every": 2, "weights_keep": 3, "decay_weights_every": 0, "milestone_tokens": 0}
    arch_on = {**arch_cfg, "weights_archive": True}
    in_arch = lambda run, name: os.path.join(run + "_archive", "checkpoints", name)
    # a link that ran before the option existed: three snapshots, and no archive
    make(out16, cfg=arch_cfg, wipe=True).train(pause_at_step=6)
    assert [s for s, _ in snapshots(out16)] == [2, 4, 6] and not os.path.exists(arch16), "no archive unless the config asks for one"
    # the next link has the option: writing step 8 prunes step 2, which has to be in the archive by then
    on16 = make(out16, cfg=arch_on)
    assert on16.resume_if_available() and on16.step == 6
    os.remove(os.path.join(out16, "PAUSED"))
    on16.train(pause_at_step=8)
    assert [s for s, _ in snapshots(out16)] == [4, 6, 8], snapshots(out16)
    assert [s for s, _ in snapshots(arch16)] == [2, 4, 6, 8], \
        f"the snapshots an earlier link wrote must be archived before the first of them is pruned: {snapshots(arch16)}"
    more16 = make(out16, cfg=arch_on)
    assert more16.resume_if_available() and more16.step == 8
    os.remove(os.path.join(out16, "PAUSED"))
    more16.train(pause_at_step=14)
    assert [s for s, _ in snapshots(out16)] == [10, 12, 14], "the run's own retention is what it was"
    assert sorted(os.listdir(os.path.join(arch16, "checkpoints"))) == [f"weights_{s:08d}.pt" for s in range(2, 15, 2)], \
        f"every snapshot of the run, and nothing else: {sorted(os.listdir(os.path.join(arch16, 'checkpoints')))}"
    assert os.path.samefile(os.path.join(out16, "checkpoints", "weights_00000014.pt"), in_arch(out16, "weights_00000014.pt")), \
        "a second name for the same file, not a copy"
    ref16 = OUT + "_arch_ref"
    shutil.rmtree(ref16 + "_archive", ignore_errors=True)
    make(ref16, cfg={**arch_cfg, "weights_keep": 100}, wipe=True).train(pause_at_step=4)
    a16 = torch.load(in_arch(out16, "weights_00000004.pt"), map_location="cpu", weights_only=False)
    b16 = torch.load(os.path.join(ref16, "checkpoints", "weights_00000004.pt"), map_location="cpu", weights_only=False)
    assert a16["step"] == 4 and all(torch.equal(a16["model"][k], b16["model"][k]) for k in b16["model"]), \
        "the archived file the run has pruned must be the step-4 model, whole"
    assert not os.path.exists(ref16 + "_archive")
    rows16 = [json.loads(l) for l in open(os.path.join(out16, "metrics.jsonl"), encoding="utf-8") if l.strip()]
    assert [(r["step"], r["new"], r["snapshots"]) for r in rows16 if r.get("event") == "weights_archived"] == \
        [(8, 4, 4), (10, 1, 5), (12, 1, 6), (14, 1, 7)], [r for r in rows16 if r.get("event", "").startswith("weights_")]
    r16 = subprocess.run([sys.executable, os.path.join(root, "scripts", "merge_weights.py"), "--run", arch16, "--upto", "14",
                          "--window-steps", "14", "--min-count", "7", "--out", os.path.join(d, "merged16.pt")],
                         cwd=root, capture_output=True, text=True, timeout=300)
    assert r16.returncode == 0, r16.stdout + r16.stderr
    assert torch.load(os.path.join(d, "merged16.pt"), map_location="cpu", weights_only=False)["merged_from"] == list(range(2, 15, 2))
    out16b = OUT + "_arch_blocked"                        # the archive cannot be made: training must not care
    for stale in (out16b + "_archive",):
        shutil.rmtree(stale, ignore_errors=True)
        if os.path.exists(stale):
            os.remove(stale)
    shutil.rmtree(out16b, ignore_errors=True)
    open(out16b + "_archive", "w").close()                # a file where the archive folder would go
    t16b = make(out16b, cfg=arch_on)
    t16b.train(pause_at_step=10)
    rows16b = [json.loads(l) for l in open(os.path.join(out16b, "metrics.jsonl"), encoding="utf-8") if l.strip()]
    assert t16b.step == 10 and [r["step"] for r in rows16b if r.get("event") == "weights_archive_failed"] == [2, 4, 6, 8, 10], \
        "a failure to archive is logged each time and the run goes on"
    assert [s for s, _ in snapshots(out16b)] == [6, 8, 10], "and the run keeps its own newest snapshots as before"
    os.remove(out16b + "_archive")
    # the checkpoint manager by itself: where a hard link is refused it copies, and never leaves half a file under a snapshot's name
    from train.checkpoint import CheckpointManager
    cm16 = CheckpointManager(os.path.join(d, "cm16", "checkpoints"))
    snap16 = lambda s: torch.save({"model": {"w": torch.full((3,), float(s))}, "step": s}, os.path.join(cm16.dir, f"weights_{s:08d}.pt"))
    snap16(1), snap16(2)
    torch.save({"x": 1}, os.path.join(cm16.dir, "ckpt_00000002.pt"))
    adir16 = cm16.archive_dir()
    assert adir16 == os.path.join(os.path.abspath(d), "cm16_archive", "checkpoints"), adir16
    real_link, real_copy = os.link, shutil.copy2

    def no_link(src, dst, **kw):
        raise OSError("this filesystem has no hard links")

    def half_copy(src, dst, **kw):
        with open(dst, "wb") as f:
            f.write(b"half")
        raise OSError("the disk went away")

    def raced_link(src, dst, **kw):
        real_link(src, dst)
        raise FileExistsError(dst)

    os.link = no_link
    try:
        assert cm16.archive_weights() == (2, 2)
        assert sorted(os.listdir(adir16)) == ["weights_00000001.pt", "weights_00000002.pt"], \
            f"snapshots only (no full checkpoint), and no temporary file left: {sorted(os.listdir(adir16))}"
        assert all(os.stat(os.path.join(adir16, n)).st_nlink == 1 for n in os.listdir(adir16)), "copies, since links were refused"
        assert float(torch.load(os.path.join(adir16, "weights_00000002.pt"), weights_only=False)["model"]["w"][0]) == 2.0
        assert cm16.archive_weights() == (2, 0), "a second call finds nothing new"
        snap16(3)
        shutil.copy2 = half_copy
        broke16 = False
        try:
            cm16.archive_weights()
        except OSError:
            broke16 = True
        shutil.copy2 = real_copy
        assert broke16 and "weights_00000003.pt" not in os.listdir(adir16), \
            "a copy that broke off must not leave a file with a snapshot's name"
        assert cm16.archive_weights() == (3, 1), "the next call makes it whole"
        assert sorted(os.listdir(adir16)) == [f"weights_{s:08d}.pt" for s in (1, 2, 3)]
        assert torch.load(os.path.join(adir16, "weights_00000003.pt"), weights_only=False)["step"] == 3
    finally:
        os.link, shutil.copy2 = real_link, real_copy
    snap16(4)
    os.link = raced_link                                  # someone else gives the file its archive name in between
    try:
        assert cm16.archive_weights() == (4, 0), "a name that appeared in the meantime is not an error and not ours to count"
    finally:
        os.link = real_link
    assert os.stat(os.path.join(adir16, "weights_00000004.pt")).st_nlink == 2, "and it is not replaced by a copy"
    from cfg import load_yaml
    real16 = lambda name: load_yaml(os.path.join(root, "configs", name))["train"].get("weights_archive")
    assert real16("ultra_h100.yaml") is True and real16("ultra_pvc.yaml") is True, "the main run archives its snapshots, on either kind of card"
    assert real16("ultra_h100_demo20.yaml") is False and real16("ultra_h100_demo25.yaml") is False, "a side run has no series to archive"
    print("  snapshots 2 to 14 all in the archive while the run keeps its newest three; written before the option was on: archived"
          " before pruned; a blocked archive does not stop the run; no links: whole copies only ✓")

    print("\n[17] the side-run configs in configs/ start their decay exactly on a milestone of the main run")
    from scripts.branch_run import schedule_of as sched17
    real17 = lambda name: load_yaml(os.path.join(root, "configs", name))
    for name17, base17, at17 in (("ultra_h100_demo20.yaml", "ultra_h100.yaml", 3), ("ultra_h100_demo25.yaml", "ultra_h100.yaml", 4),
                                 ("ultra_pvc_demo20.yaml", "ultra_pvc.yaml", 3), ("ultra_pvc_demo50.yaml", "ultra_pvc.yaml", 9)):
        c17, b17 = real17(name17), real17(base17)
        s17 = sched17(c17["train"], int(c17["model"]["seq_len"]))
        m17 = sched17(b17["train"], int(b17["model"]["seq_len"]))
        every17 = int(float(b17["train"]["milestone_tokens"]) // m17["tokens_per_step"])
        assert every17 == 4768 and s17["tokens_per_step"] == m17["tokens_per_step"] == 1_048_576, (name17, every17, s17)
        assert s17["decay_start_step"] == at17 * every17, \
            f"{name17}: the decay starts at step {s17['decay_start_step']:,}, the main run's milestone is {at17 * every17:,}"
        assert c17["model"] == b17["model"], f"{name17}: a side run trains the main run's model"
        assert c17["train"]["micro_batch"] == b17["train"]["micro_batch"], f"{name17}: the micro-batch must be what its cards hold"
        assert s17["decay_shape"] == "linear" and c17["train"].get("weights_archive") is False and float(c17["train"]["milestone_tokens"]) == 0
    print("  15B, 20B and 45B: each config's decay begins on the checkpoint it is meant for, with the main run's model and tokens per step ✓")

    print("\n[18] a config for cards over several nodes is its one-node config with the gradient in pieces of 512 MB, and nothing else")
    for nodes18, one18 in (("ultra_pvc_nodes.yaml", "ultra_pvc.yaml"), ("ultra_pvc_demo20_nodes.yaml", "ultra_pvc_demo20.yaml"),
                           ("ultra_pvc_demo50_nodes.yaml", "ultra_pvc_demo50.yaml")):
        n18, o18 = real17(nodes18), real17(one18)
        assert o18["train"]["ddp_bucket_mb"] == "whole" and n18["train"]["ddp_bucket_mb"] == 512, \
            f"{nodes18}: one piece of 4 GiB or more came back wrong across nodes, so the pieces are 512 MB there: {n18['train']['ddp_bucket_mb']!r}"
        n18["train"]["ddp_bucket_mb"] = o18["train"]["ddp_bucket_mb"]
        assert n18 == o18, f"{nodes18} must train exactly what {one18} trains: " \
            + str(sorted(k for k in set(n18["train"]) | set(o18["train"]) if n18["train"].get(k) != o18["train"].get(k)) or
                  sorted(k for k in set(n18) | set(o18) if n18.get(k) != o18.get(k)))
    print("  the main run and both side runs: the same schedule, model and name across nodes as on one ✓")

    print("\n" + "=" * 72)
    print("ALL CHECKS PASSED ✅")
    print("=" * 72)


if __name__ == "__main__":
    main()
