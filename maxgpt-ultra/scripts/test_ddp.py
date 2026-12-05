"""Multi-GPU (DDP) correctness test, on CPU with 2 processes (gloo), no GPU needed.

The claim under test: training on N ranks is the SAME optimization as training on one.
So we run the tiny model single-process, then under `torchrun --nproc_per_node=2` with the
same config, and compare the final weights. Also checked: the data loaders hand each rank a
disjoint slice whose union is exactly what one process would have read; fp16 loss scaling
under DDP matches fp32 DDP bit for bit; the sharded DPO reference precompute matches the
single-process one; a GUI pause (stop file seen by rank 0 only) stops every rank cleanly; a
run that stops and continues with a different number of ranks ends with the same weights; the
size of the pieces the gradient travels in is the config's and changes no weight; one piece for
the whole gradient is used only after a test exchange of that size came back right.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_ddp.py
"""
import copy
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # maxgpt-ultra/
sys.path.insert(0, ROOT)

import numpy as np
import torch

from model import ModelConfig, MaxGPTUltra
from tokenizer.tokenizer import train_tokenizer, UltraTokenizer
from data.prepare import tokenize_to_shards
from data.loader import PackedShardDataset
from posttrain.sft_data import SFTDataset
from posttrain.dpo import DPODataset, DPOTrainer
from train.trainer import Trainer
from train import dist as D

TOK = "/tmp/maxgpt_ultra_ddp_tok.json"
SHARDS = "/tmp/maxgpt_ultra_ddp_shards"
OUT = "/tmp/maxgpt_ultra_ddp"
SEQ = 16
STEPS = 6
SWITCH_AT = 3        # the step at which the "change of GPU count" runs stop one job and start the next
DOCS = [
    "The cat sat on the mat while the dog ran in the yard near the old red barn.",
    "Numbers like 7 and 42 and 100 show up when we count things in the world.",
    "def square(n):\n    return n * n\n\nprint(square(9))",
    "Attention lets each token look at the others; that is the core transformer idea.",
    "say a b x y the assistant answers the user with a short reply yes no good",
] * 80
PREFS = [
    {"prompt": [{"role": "user", "content": "say a"}], "chosen": "a", "rejected": "b"},
    {"prompt": [{"role": "user", "content": "say x"}], "chosen": "x", "rejected": "y"},
] * 40
CHATS = [{"messages": [{"role": "user", "content": "say a"}, {"role": "assistant", "content": "a b x y"}]},
         {"messages": [{"role": "user", "content": "say x"}, {"role": "assistant", "content": "x y a b"}]}] * 30
TCFG = {"micro_batch": 2, "grad_accum": 4, "total_tokens": SEQ * 2 * 4 * 400, "warmup_tokens": SEQ * 2 * 4 * 5, "rank_shares_auto": False,
        "lr": 3e-3, "decay_frac": 0.2, "grad_clip": 1.0, "z_loss": 1e-4, "autosave_minutes": 9999,
        "log_every": 2, "keep_last_k": 1}
DPO_TCFG = {"batch_size": 4, "grad_accum": 2, "total_steps": 60, "warmup_steps": 2, "lr": 5e-4, "decay_frac": 0.1,
            "weight_decay": 0.0, "autosave_minutes": 9999, "log_every": 1000, "precompute_ref": True, "compile": False}


def build_model(vocab):
    torch.manual_seed(123)          # identical init in every process
    return MaxGPTUltra(ModelConfig(vocab_size=vocab, d_model=128, n_layers=2, n_heads=4,
                                   n_kv_heads=2, mlp_hidden=256, seq_len=SEQ))


ANN = SHARDS + "_anneal"
LAST = {}            # what the last run_pretrain saw of DDP's buckets (in a worker)
SMALL_BUCKET_MB = 0.05


def make_anneal_shards():
    import json as _j
    V = UltraTokenizer(TOK).vocab_size                 # anneal tokens = the top 50 ids of the real vocab
    os.makedirs(ANN, exist_ok=True)
    rows = []
    for i in range(2):
        a = (V - 50 + (np.arange(3000) * 5 + i) % 50).astype(np.uint16); a.tofile(os.path.join(ANN, f"shard_{i:05d}.bin"))
        rows.append({"name": f"shard_{i:05d}.bin", "tokens": int(len(a))})
    _j.dump({"dtype": "uint16", "eot_id": 1, "shards": rows, "total_tokens": 6000}, open(os.path.join(ANN, "meta.json"), "w"))


def run_pretrain(out, precision, stop_file=None, optimizer="adamw", extra=None):
    tok = UltraTokenizer(TOK)
    model = build_model(tok.vocab_size)
    tr = Trainer(model, PackedShardDataset(SHARDS, SEQ), {**TCFG, "precision": precision, "optimizer": optimizer, **(extra or {})},
                 device="cpu", out_dir=out, seed=0, stop_file=stop_file)
    tr.train(max_steps=STEPS)
    LAST.clear()
    if hasattr(tr.net, "bucket_bytes_cap"):         # under DDP: the cap it was given and the pieces it made
        LAST["cap"] = int(tr.net.bucket_bytes_cap)
        LAST["grad_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        log = tr.net._get_ddp_logging_data()        # after the first step DDP lays its buckets out again: that is the layout in use
        sizes = str(log.get("rebuilt_bucket_sizes") or log.get("bucket_sizes", ""))
        LAST["buckets"] = [int(x) for x in sizes.split(",") if x.strip()]
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, tr.step


def run_segment(out, upto, resume, optimizer="normuon"):
    """Train the run in `out` up to step `upto`, from scratch or from its checkpoint (one job of a chain).
    Returns (weights, the step it started from, the step it reached)."""
    tok = UltraTokenizer(TOK)
    model = build_model(tok.vocab_size)
    tr = Trainer(model, PackedShardDataset(SHARDS, SEQ), {**TCFG, "precision": "fp32", "optimizer": optimizer},
                 device="cpu", out_dir=out, seed=0)
    if resume:
        assert tr.resume_if_available(), f"nothing to resume from in {out}"
    start = tr.step
    tr.train(max_steps=upto - tr.step)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, start, tr.step


def run_dpo(out):
    tok = UltraTokenizer(TOK)
    policy = build_model(tok.vocab_size)
    ref = copy.deepcopy(policy)
    data = DPODataset(PREFS, tok, SEQ)
    tr = DPOTrainer(policy, ref, data, DPO_TCFG, "cpu", out, beta=0.1, seed=0)
    tr.train(max_steps=8)
    return ({k: v.detach().clone() for k, v in policy.state_dict().items()},
            torch.from_numpy(data.ref_c.copy()), torch.from_numpy(data.ref_r.copy()), tr.step)


def worker(mode: str) -> None:
    """Runs inside each torchrun process."""
    info = D.init_distributed("cpu")     # CPU ranks even on a GPU box (gloo)
    out = os.path.join(OUT, mode)
    if mode == "pause":
        stop = os.path.join(out, "STOP")
        if info["rank"] == 0:            # only rank 0 sees the pause request, as with the GUI
            os.makedirs(out, exist_ok=True)
            open(stop, "w").close()
        _, step = run_pretrain(out, "fp32", stop_file=stop)
        res = {"step": step}
    elif mode.startswith("pretrain-"):
        prec, _, opt = mode.split("-", 1)[1].partition("-")     # e.g. pretrain-fp32, pretrain-fp16-normuon, pretrain-fp32-shares
        extra = {"rank_shares": [3, 1]} if opt == "shares" else None    # unequal shares of the 4 micro-steps
        if opt == "auto":                                                   # auto-balance, re-deal every 2 steps
            extra = {"rank_shares_auto": True, "rank_shares_every": 2, "rank_shares_smooth": 1.0, "log_every": 1}
            os.environ["MAXGPT_TEST_SLOW_RANK"] = "1"
            os.environ["MAXGPT_TEST_SLOW_SECS"] = "0.15"
        if opt == "anneal":                                                 # annealing blend on from step 2, half of each step
            extra = {"anneal": {"shards": ANN, "frac": 0.5, "ramp_tokens": 0, "start": 2}}
        if opt == "bucketwhole":                                            # the whole gradient as one piece
            extra = {"ddp_bucket_mb": "whole"}
        if opt == "bucketsmall":                                            # many small pieces
            extra = {"ddp_bucket_mb": SMALL_BUCKET_MB}
        if opt == "bucketaside":                                            # one piece asked for, and the test exchange of one
            extra = {"ddp_bucket_mb": "whole"}                              # piece comes back damaged on rank 1 alone
            real = D.prove_exchange

            def damaged(n, dev, mb):
                hit = (lambda bufs: bufs[-1][-3:].add_(1.0)) if (mb == 0 and info["rank"] == 1) else None
                return real(n, dev, mb, settle=0.05, spoil=hit)
            D.prove_exchange = damaged
        plain = ("", "shares", "auto", "anneal", "bucketwhole", "bucketsmall", "bucketaside")
        w, step = run_pretrain(out, prec, optimizer=("adamw" if opt in plain else opt), extra=extra)
        res = {"weights": w, "step": step, **LAST}
    elif mode == "switch-1to2":          # one process trained the first steps in this folder; two ranks carry on
        w, start, step = run_segment(out, STEPS, resume=True)
        res = {"weights": w, "start": start, "step": step}
    elif mode == "switch-2to1":          # two ranks train the first steps; one process carries on afterwards
        w, start, step = run_segment(out, SWITCH_AT, resume=False)
        res = {"weights": w, "start": start, "step": step}
    elif mode == "dpo":
        w, rc, rr, step = run_dpo(out)
        res = {"weights": w, "ref_c": rc, "ref_r": rr, "step": step}
    else:
        raise SystemExit(f"unknown worker mode {mode}")
    torch.save(res, os.path.join(out, f"rank{info['rank']}.pt"))
    D.cleanup()


def torchrun(mode: str) -> str:
    """Launch 2 workers. On Linux: real torchrun with the same flags the GUI server uses. On
    macOS torchrun's launcher stalls resolving the hostname on some networks, so there the
    workers get the same RANK/WORLD_SIZE/MASTER_* environment torchrun would set, directly
    (identical code path inside the trainer). Returns rank 0's combined output."""
    out = os.path.join(OUT, mode)
    os.makedirs(out, exist_ok=True)
    for f in ("rank0.pt", "rank1.pt", "metrics.jsonl"):
        try:
            os.remove(os.path.join(out, f))
        except OSError:
            pass
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    launcher = os.environ.get("MAXGPT_TEST_LAUNCHER", "env" if sys.platform == "darwin" else "torchrun")
    if launcher == "torchrun":
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--rdzv-backend=c10d",
               "--rdzv-endpoint=127.0.0.1:0", "--nproc_per_node=2",
               "--redirects", "3", "--tee", "0:3", "--log-dir", os.path.join(out, "ranks"),
               os.path.abspath(__file__), "--worker", mode]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600, env=env)
        text = r.stdout + r.stderr
        assert r.returncode == 0, f"torchrun {mode} failed (rc={r.returncode}):\n{text[-3000:]}"
        return text
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    procs = []
    for rank in (0, 1):
        e = {**env, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
             "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
        if sys.platform == "darwin":
            e["GLOO_SOCKET_IFNAME"] = "lo0"
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", mode],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      cwd=ROOT, env=e))
    outs = []
    for pr in procs:
        try:
            outs.append(pr.communicate(timeout=600)[0])
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            raise AssertionError(f"{mode}: a rank hung (deadlock between ranks?)")
    for rank, (pr, o) in enumerate(zip(procs, outs)):
        assert pr.returncode == 0, f"{mode} rank {rank} failed (rc={pr.returncode}):\n{o[-3000:]}"
    return outs[0]


def load_ranks(mode):
    return [torch.load(os.path.join(OUT, mode, f"rank{r}.pt"), weights_only=False) for r in (0, 1)]


def same_weights(a, b, exact=False, atol=1e-5):
    for k in a:
        if exact:
            assert torch.equal(a[k], b[k]), f"{k} differs"
        else:
            assert torch.allclose(a[k], b[k], atol=atol, rtol=1e-4), \
                f"{k} differs (max abs {float((a[k] - b[k]).abs().max()):.2e})"


def rows(x):
    return sorted(tuple(r.tolist()) for r in x)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return

    print("=" * 72)
    print("MaxGPT-Ultra multi-GPU (DDP) test: 2 CPU processes vs 1")
    print("=" * 72)
    print("\n[setup] tiny tokenizer + shards (fresh: a stale run dir would hand DPO a cached reference table)")
    import shutil
    shutil.rmtree(OUT, ignore_errors=True)
    train_tokenizer(iter(DOCS), vocab_size=1200, out_path=TOK)
    tok = UltraTokenizer(TOK)
    tokenize_to_shards(DOCS, tok, SHARDS, shard_size=1024)

    print("\n[1] loaders: two ranks read disjoint slices whose union is the single-process read")
    single = PackedShardDataset(SHARDS, SEQ)
    r0, r1 = PackedShardDataset(SHARDS, SEQ), PackedShardDataset(SHARDS, SEQ)
    r0.shard(0, 2)
    r1.shard(1, 2)
    one = [single.next_batch(2)[0] for _ in range(4)]                     # 4 micro-steps of 2
    two = [d.next_batch(2)[0] for d in (r0, r1) for _ in range(2)]        # 2 ranks x 2 micro-steps of 2
    assert rows(torch.cat(one)) == rows(torch.cat(two)), "packed loader: rank slices != single read"
    assert single.pos == r0.pos == r1.pos, (single.pos, r0.pos, r1.pos)
    print(f"  PackedShardDataset: 8 windows, same set, pos {single.pos} on every rank ✓")
    s1 = SFTDataset(CHATS, tok, SEQ)
    s0, s2 = SFTDataset(CHATS, tok, SEQ), SFTDataset(CHATS, tok, SEQ)
    s0.shard(0, 2)
    s2.shard(1, 2)
    one = [s1.next_batch(2)[0] for _ in range(4)]
    two = [d.next_batch(2)[0] for d in (s0, s2) for _ in range(2)]
    assert rows(torch.cat(one)) == rows(torch.cat(two)), "SFT loader: rank slices != single read"
    assert s1.pos == s0.pos == s2.pos
    print(f"  SFTDataset: same set, pos {s1.pos} on every rank ✓")
    d1 = DPODataset(PREFS, tok, SEQ)
    d0, d2 = DPODataset(PREFS, tok, SEQ), DPODataset(PREFS, tok, SEQ)
    d0.shard(0, 2)
    d2.shard(1, 2)
    one = [d1.next_batch(4)[0] for _ in range(2)]                          # bs 4 x 2 micro-steps
    two = [d.next_batch(2)[0] for _ in range(2) for d in (d0, d2)]         # bs 2/rank x 2 micro-steps
    assert rows(torch.cat(one)) == rows(torch.cat(two)) and d1.pos == d0.pos == d2.pos
    print(f"  DPODataset: same set, pos {d1.pos} on every rank ✓")
    # unequal shares: rank 0 takes 3 windows of every 4-window block, rank 1 takes 1
    u0, u1 = PackedShardDataset(SHARDS, SEQ), PackedShardDataset(SHARDS, SEQ)
    u0.shard(0, 2, shares=[3, 1]); u1.shard(1, 2, shares=[3, 1])
    single2 = PackedShardDataset(SHARDS, SEQ)
    one = [single2.next_batch(1)[0] for _ in range(8)]                    # 2 steps x 4 windows
    two = [u0.next_batch(1)[0] for _ in range(6)] + [u1.next_batch(1)[0] for _ in range(2)]
    assert rows(torch.cat(one)) == rows(torch.cat(two)), "unequal shares: union of rank windows != single read"
    assert single2.pos == u0.pos == u1.pos, (single2.pos, u0.pos, u1.pos)
    print(f"  unequal shares [3,1]: same 8 windows over 2 steps, pos {u0.pos} on both ranks ✓")

    print("\n[2] single-process reference runs")
    w_single, step_single = run_pretrain(os.path.join(OUT, "single"), "fp32")
    dpo_single = run_dpo(os.path.join(OUT, "dpo-single"))
    print(f"  pretrain {step_single} steps, dpo {dpo_single[3]} steps ✓")

    print("\n[3] torchrun x2 (fp32): ranks agree exactly, and match the single-process weights")
    text = text3 = torchrun("pretrain-fp32")
    a, b = load_ranks("pretrain-fp32")
    assert a["step"] == b["step"] == step_single, (a["step"], b["step"], step_single)
    same_weights(a["weights"], b["weights"], exact=True)
    same_weights(a["weights"], w_single)
    mx = max(float((a["weights"][k] - w_single[k]).abs().max()) for k in w_single)
    assert "[train] precision=fp32" in text and "gpus=2" in text, "rank-0 output did not reach stdout"
    with open(os.path.join(OUT, "pretrain-fp32", "metrics.jsonl"), encoding="utf-8") as f:
        metas = [json.loads(l) for l in f if '"meta"' in l]
    assert len(metas) == 1 and metas[0]["tokens_per_step"] == SEQ * 2 * 4, metas
    print(f"  rank0 == rank1 bit for bit; vs single max |diff| {mx:.1e}; one metrics writer ✓")

    print("\n[4] torchrun x2 (fp16 loss scaling): identical to the fp32 DDP run")
    torchrun("pretrain-fp16")
    c, _ = load_ranks("pretrain-fp16")
    same_weights(c["weights"], a["weights"], exact=True)
    print("  bit-identical ✓")

    print("\n[5] torchrun x2 DPO: sharded reference precompute + DDP policy match single-process")
    torchrun("dpo")
    p0, p1 = load_ranks("dpo")
    same_weights(p0["weights"], p1["weights"], exact=True)
    assert torch.allclose(p0["ref_c"], dpo_single[1], atol=1e-4) and torch.allclose(p0["ref_r"], dpo_single[2], atol=1e-4)
    assert torch.allclose(p1["ref_c"], dpo_single[1], atol=1e-4), "rank 1 did not receive the full reference table"
    same_weights(p0["weights"], dpo_single[0], atol=1e-4)
    assert p0["step"] == dpo_single[3]
    print(f"  reference logprobs match; policy after {p0['step']} steps matches ✓")

    print("\n[5b] torchrun x2 with unequal shares [3,1]: ranks agree exactly and match single-process")
    torchrun("pretrain-fp32-shares")
    s0, s1 = load_ranks("pretrain-fp32-shares")
    assert s0["step"] == s1["step"] == step_single
    same_weights(s0["weights"], s1["weights"], exact=True)
    same_weights(s0["weights"], w_single)
    mx = max(float((s0["weights"][k] - w_single[k]).abs().max()) for k in w_single)
    print(f"  rank0 == rank1 bit for bit; vs single max |diff| {mx:.1e} ✓")

    print("\n[5d] annealing blend under DDP: ranks agree exactly and match the single-process blended run")
    make_anneal_shards()
    w_an, step_an = run_pretrain(os.path.join(OUT, "single-anneal"), "fp32",
                                 extra={"anneal": {"shards": ANN, "frac": 0.5, "ramp_tokens": 0, "start": 2}})
    torchrun("pretrain-fp32-anneal")
    b0, b1 = load_ranks("pretrain-fp32-anneal")
    assert b0["step"] == b1["step"] == step_an
    same_weights(b0["weights"], b1["weights"], exact=True)
    same_weights(b0["weights"], w_an)
    assert any(w_an[k].ne(w_single[k]).any() for k in w_single), "the anneal stream had no effect on training"
    print("  rank0 == rank1 bit for bit; 2-rank blended run matches single-process blended run ✓")

    print("\n[5c] auto-balancing: a slow rank ends up with fewer micro-steps, results still match single-process")
    text = torchrun("pretrain-fp32-auto")
    a0, a1 = load_ranks("pretrain-fp32-auto")
    assert a0["step"] == a1["step"] == step_single
    same_weights(a0["weights"], a1["weights"], exact=True)
    same_weights(a0["weights"], w_single)
    import json as _json
    with open(os.path.join(OUT, "pretrain-fp32-auto", "metrics.jsonl"), encoding="utf-8") as f:
        shares = [_json.loads(l)["rank_shares"] for l in f if "rank_shares" in l]
    assert shares and shares[-1][0] > shares[-1][1], f"shares did not move toward the fast rank: {shares}"
    print(f"  shares over the run: {shares[0]} -> {shares[-1]} (rank 1 slowed artificially); weights match single ✓")

    print("\n[6] torchrun x2 with NorMuon: ranks agree exactly and match the single-process NorMuon run")
    w_nm, _ = run_pretrain(os.path.join(OUT, "single-normuon"), "fp32", optimizer="normuon")
    torchrun("pretrain-fp32-normuon")
    n0, n1 = load_ranks("pretrain-fp32-normuon")
    same_weights(n0["weights"], n1["weights"], exact=True)
    same_weights(n0["weights"], w_nm)
    mx = max(float((n0["weights"][k] - w_nm[k]).abs().max()) for k in w_nm)
    print(f"  rank0 == rank1 bit for bit; vs single max |diff| {mx:.1e} ✓")

    print("\n[6b] a run that changes its GPU count between jobs ends where a run that never did ends")
    d12 = os.path.join(OUT, "switch-1to2")
    _, s_from, s_to = run_segment(d12, SWITCH_AT, resume=False)            # job 1: one process, then a checkpoint
    assert (s_from, s_to) == (0, SWITCH_AT), (s_from, s_to)
    torchrun("switch-1to2")                                                # job 2: two ranks resume and finish
    x0, x1 = load_ranks("switch-1to2")
    assert x0["start"] == x1["start"] == SWITCH_AT, f"the two-rank job did not resume at step {SWITCH_AT}: {x0['start']}, {x1['start']}"
    assert x0["step"] == x1["step"] == STEPS, (x0["step"], x1["step"])
    same_weights(x0["weights"], x1["weights"], exact=True)
    same_weights(x0["weights"], w_nm)
    mx12 = max(float((x0["weights"][k] - w_nm[k]).abs().max()) for k in w_nm)
    torchrun("switch-2to1")                                                # job 1: two ranks, then a checkpoint
    y0, y1 = load_ranks("switch-2to1")
    assert y0["step"] == y1["step"] == SWITCH_AT, (y0["step"], y1["step"])
    w21, s_from, s_to = run_segment(os.path.join(OUT, "switch-2to1"), STEPS, resume=True)   # job 2: one process
    assert (s_from, s_to) == (SWITCH_AT, STEPS), (s_from, s_to)
    same_weights(w21, w_nm)
    mx21 = max(float((w21[k] - w_nm[k]).abs().max()) for k in w_nm)
    assert any(y0["weights"][k].ne(w_nm[k]).any() for k in w_nm), "the weights at the switch equal the final ones: the second job trained nothing"
    print(f"  1 -> 2 processes at step {SWITCH_AT}: max |diff| vs one uninterrupted process {mx12:.1e}; 2 -> 1: {mx21:.1e} ✓")

    print("\n[6c] the pieces the gradient travels in: the config sets their size, and no weight depends on it")
    said = torchrun("pretrain-fp32-bucketwhole")
    torchrun("pretrain-fp32-bucketsmall")
    w0, w1 = load_ranks("pretrain-fp32-bucketwhole")
    t0, t1 = load_ranks("pretrain-fp32-bucketsmall")
    grad = a["grad_bytes"]
    assert a["cap"] == 25 * 2 ** 20, f"without the setting DDP should keep its own 25 MB, not {a['cap']} bytes"
    assert w0["cap"] == w1["cap"] and grad <= w0["cap"] < grad + 2 * 2 ** 20, \
        f"'whole' should give a cap just above the gradient's {grad} bytes, not {w0['cap']}"
    assert t0["cap"] == t1["cap"] == int(SMALL_BUCKET_MB * 2 ** 20), f"{SMALL_BUCKET_MB} MB asked, DDP got {t0['cap']} bytes"
    line = f"in pieces of up to {w0['cap'] / 2 ** 20:,.0f} MB (ddp_bucket_mb: whole)"
    assert line in said, f"the trainer did not say what DDP was given ({line!r} not in its output)"
    assert "ddp_bucket_mb" not in text3, "a run without the setting should not print a line about it"
    assert sum(w0["buckets"]) == sum(t0["buckets"]) == grad, (w0["buckets"], t0["buckets"], grad)
    assert len(w0["buckets"]) == 1 and len(t0["buckets"]) >= 6, \
        f"'whole' should travel as one piece and the small cap as many: {len(w0['buckets'])} and {len(t0['buckets'])} pieces"
    for other, name in ((w0, "whole"), (w1, "whole, rank 1"), (t0, "small"), (t1, "small, rank 1")):
        try:
            same_weights(other["weights"], a["weights"], exact=True)
        except AssertionError as e:
            raise AssertionError(f"bucket size {name}: the weights differ from the run with PyTorch's own size ({e})")
    for mod in (torch.nn.Linear(2000, 2000), torch.nn.Linear(1200, 1500).double()):     # 16 MB of float32, 14 MB of float64
        need = sum(p.numel() * p.element_size() for p in mod.parameters())
        got = D.bucket_cap_mb(mod, "whole") * 2 ** 20
        assert need <= got < need + 2 * 2 ** 20, f"'whole' for a gradient of {need} bytes gave a cap of {got:.0f}"
    part = torch.nn.Linear(2000, 2000)
    part.weight.requires_grad_(False)                # a frozen tensor has no gradient to send
    assert D.bucket_cap_mb(part, "whole") * 2 ** 20 < 3 * 2 ** 20, D.bucket_cap_mb(part, "whole")
    assert D.bucket_cap_mb(part, None) is None and D.bucket_cap_mb(part, "") is None
    assert D.bucket_cap_mb(part, 40) == 40.0 and D.bucket_cap_mb(part, 0.5) == 0.5 and D.bucket_cap_mb(part, " Whole ") == 2.0
    for bad in (0, -3, True, "big", [5]):
        try:
            D.bucket_cap_mb(build_model(tok.vocab_size), bad)
        except ValueError:
            continue
        raise AssertionError(f"ddp_bucket_mb {bad!r} was accepted")
    print(f"  gradient {grad:,} bytes: {len(a['buckets'])} piece(s) by default, {len(w0['buckets'])} with whole, "
          f"{len(t0['buckets'])} with {SMALL_BUCKET_MB} MB; all three end on the same weights bit for bit ✓")

    print("\n[6d] one piece is used only after a test exchange of the gradient's size came back right on these processes")
    proved = (f"[train] exchange check: one piece of {grad // 4:,} values ({grad / 2 ** 20:,.0f} MB) came back right in every value "
              f"on all 2 processes (the exchange took ")
    assert proved in said and said.index(proved) < said.index(line), f"the trainer did not test the exchange before using one piece:\n{said[-1500:]}"
    for name, text in (("PyTorch's own size", text3), ("a small size", torchrun("pretrain-fp32-bucketsmall"))):
        assert "exchange check" not in text.lower(), f"a run with {name} has nothing to prove and should test nothing"
    assert not os.path.exists(os.path.join(OUT, "pretrain-fp32-bucketwhole", "EXCHANGE_WRONG")), "a marker was left by an exchange that was right"
    os.makedirs(os.path.join(OUT, "pretrain-fp32-bucketaside"), exist_ok=True)
    with open(os.path.join(OUT, "pretrain-fp32-bucketaside", "EXCHANGE_WRONG"), "w", encoding="utf-8") as f:
        f.write("what an earlier job of the run found on another node\n")   # the file is a record: a new line must not replace it
    said = torchrun("pretrain-fp32-bucketaside")                           # the test exchange comes back damaged on rank 1 alone
    s0, s1 = load_ranks("pretrain-fp32-bucketaside")
    assert s0["cap"] == s1["cap"] == 25 * 2 ** 20, f"with one piece set aside DDP should keep its own 25 MB, not {s0['cap']} and {s1['cap']} bytes"
    for other, name in ((s0, "rank 0"), (s1, "rank 1")):
        try:
            same_weights(other["weights"], a["weights"], exact=True)
        except AssertionError as e:
            raise AssertionError(f"one piece set aside, {name}: the weights differ from the run with PyTorch's own size ({e})")
    assert "[train] EXCHANGE CHECK FAILED: one piece of" in said and "came back with wrong values on 1 of 2 processes" in said, said[-1500:]
    assert proved not in said, "the trainer said the exchange was right when it was not"
    told = "MB (ddp_bucket_mb: whole, set aside: the test exchange of one piece was not exact)"
    assert f"in pieces of up to 25 {told}" in said, f"the trainer did not say that it set the setting aside:\n{said[-1500:]}"
    with open(os.path.join(OUT, "pretrain-fp32-bucketaside", "EXCHANGE_WRONG"), encoding="utf-8") as f:
        marker = f.read()
    assert marker.startswith("what an earlier job of the run found on another node\n") and marker.count("\n") == 2, \
        f"the marker should keep what earlier jobs wrote and add one line:\n{marker}"
    assert f", 2 processes: one piece of {grad // 4:,} values came back with wrong values" in marker \
        and marker.rstrip().endswith("(ddp_bucket_mb: whole set aside)") and f" on {platform.node().split('.')[0]}, " in marker, marker
    print(f"  right: one piece, said before use; damaged on one rank: both ranks train with 25 MB pieces to the same weights, "
          f"and the run folder holds a marker ✓")

    print("\n[7] pause: stop file seen by rank 0 only -> every rank exits cleanly")
    text = torchrun("pause")
    q0, q1 = load_ranks("pause")
    assert q0["step"] == q1["step"] == 0, (q0["step"], q1["step"])
    with open(os.path.join(OUT, "pause", "metrics.jsonl"), encoding="utf-8") as f:
        assert any('"paused"' in l for l in f), "no paused event logged"
    print("  both ranks stopped at step 0 with a paused event ✓")

    print("\n" + "=" * 72)
    print("ALL CHECKS PASSED ✅")
    print("=" * 72)


if __name__ == "__main__":
    main()
