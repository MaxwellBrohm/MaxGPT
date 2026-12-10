"""CPU smoke test for SFT (supervised fine-tuning).

Checks the three things that must be right: assistant-only loss masking, the all-masked
batch can't NaN, and a tiny model actually learns to produce the assistant reply after
fine-tuning on chat data.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_sft.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/

import torch

from model import ModelConfig, MaxGPTUltra, generate
from tokenizer.tokenizer import train_tokenizer, UltraTokenizer
from posttrain.sft_data import encode_chat_example, SFTDataset
from train.trainer import Trainer

TOK = "/tmp/maxgpt_ultra_sft_tok.json"
OUT = "/tmp/maxgpt_ultra_sft_run"

# enough text to train a usable tiny tokenizer that covers our chat tokens
CORPUS = ["ping pong hello world the assistant replies politely and helpfully to the user",
          "You are a terse assistant. ping pong hello world test reply done."] * 200

EXAMPLES = [
    {"messages": [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}]},
    {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]},
] * 80


def main() -> None:
    print("=" * 72)
    print("MaxGPT-Ultra SFT smoke test")
    print("=" * 72)

    train_tokenizer(iter(CORPUS), vocab_size=800, out_path=TOK)
    tok = UltraTokenizer(TOK)

    print("\n[1] assistant-only loss masking")
    toks, sup = encode_chat_example(
        [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}], tok)
    supervised = tok.decode([t for t, s in zip(toks, sup) if s])
    unsupervised = tok.decode([t for t, s in zip(toks, sup) if not s])
    print(f"  supervised tokens decode to: {supervised!r}")
    assert "pong" in supervised and "ping" not in supervised, "masking supervised the wrong tokens"
    assert "ping" in unsupervised, "user text should be unsupervised"
    print("  loss is on the assistant reply only ✓")

    print("\n[2] all-masked batch does not NaN")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=96, n_layers=2, n_heads=4,
                      n_kv_heads=2, mlp_hidden=192, seq_len=64)     # 64: room for two packed chats in [4]/[5]
    m = MaxGPTUltra(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.full((2, 16), -100)
    _, loss = m(x, y)
    assert torch.isfinite(loss), "all-masked batch produced non-finite loss"
    print(f"  all-masked loss = {float(loss):.3f} (finite) ✓")

    print("\n[4] document mask: a packed conversation's logits ignore its neighbour entirely")
    ta, _ = encode_chat_example([{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}], tok)
    tb, _ = encode_chat_example([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}], tok)
    ta = ta + [tok.eos_id]                          # conversation A ends with the separator
    packed = torch.tensor([ta + tb])
    assert packed.size(1) <= cfg.seq_len, packed.size(1)
    m.eval()
    m.doc_mask, m.doc_sep_id = True, tok.eos_id
    with torch.no_grad():
        ref_b = m(packed)[0][0, len(ta):]
        g = torch.Generator().manual_seed(1)
        other = packed.clone()
        other[0, :len(ta) - 1] = torch.randint(0, cfg.vocab_size, (len(ta) - 1,), generator=g)   # rewrite A, keep its separator
        got_b = m(other)[0][0, len(ta):]
        assert torch.equal(ref_b, got_b), "B's logits changed when A's tokens changed: the mask leaks"
        m.doc_mask = False
        leak_b = m(other)[0][0, len(ta):]
        assert not torch.allclose(ref_b, leak_b, atol=1e-6), "without the mask B should see A (sanity)"
        m.doc_mask = True
    print(f"  {len(tb)} B positions bit-identical under a rewritten A; they differ once the mask is off ✓")

    print("\n[5] document mask: a packed conversation matches the same conversation alone (RoPE is relative)")
    with torch.no_grad():
        alone_b = m(torch.tensor([tb]))[0][0]
        assert torch.allclose(ref_b, alone_b, atol=1e-4, rtol=1e-4), float((ref_b - alone_b).abs().max())
        m.doc_mask = False
        packed_nomask_b = m(packed)[0][0, len(ta):]
        assert not torch.allclose(packed_nomask_b, alone_b, atol=1e-4, rtol=1e-4), "sanity: without the mask packing changes B"
        m.doc_mask = True
    m.train()
    print(f"  max |packed - alone| = {float((ref_b - alone_b).abs().max()):.2e} ✓")

    print("\n[6] decontamination: a conversation quoting 13 words of an eval example is dropped")
    import json as _json, tempfile
    from posttrain.sft_data import Decontaminator, ReplayBlend, clean_messages
    bench = tempfile.mkdtemp(prefix="mgu_bench_")
    ctx = "the quick brown fox jumps over the lazy dog while the cat watches from the window sill"
    with open(os.path.join(bench, "piqa.jsonl"), "w") as f:
        f.write(_json.dumps({"context": ctx, "choices": [" a", " b"], "answer": 0}) + "\n")
    dc = Decontaminator(bench)
    assert dc.sources == 1 and dc.grams
    quoted = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Sure: " + ctx.upper() + "!"}]
    clean = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "the quick brown fox is a common typing sentence about a dog"}]
    assert dc.conversation_contaminated(quoted) and not dc.conversation_contaminated(clean)
    assert not Decontaminator("/tmp/no_such_bench_dir").is_contaminated(ctx)      # no suite -> nothing dropped
    assert clean_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]) is not None
    assert clean_messages([{"role": "user", "content": "hi"}]) is None                       # must end with the assistant
    assert clean_messages([{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}]) is None
    assert clean_messages([{"role": "user", "content": "  "}, {"role": "assistant", "content": "y"}]) is None
    print("  13-gram overlap dropped (case-insensitive), paraphrase kept, role/empty filters hold ✓")

    print("\n[7] replay blend: 25% of every batch is plain pretraining windows, state round-trips")
    from data.prepare import tokenize_to_shards
    from data.loader import PackedShardDataset
    shards7 = "/tmp/maxgpt_ultra_sft_replay_shards"
    import shutil; shutil.rmtree(shards7, ignore_errors=True)
    tokenize_to_shards(CORPUS, tok, shards7, shard_size=2048)
    blend = ReplayBlend(SFTDataset(EXAMPLES, tok, seq_len=24), PackedShardDataset(shards7, 24), frac=0.25)
    x7, y7 = blend.next_batch(8)
    assert x7.shape == (8, 24) and y7.shape == (8, 24)
    masked_rows = int((y7 == -100).any(dim=1).sum())          # SFT windows carry -100 somewhere; replay windows never do
    assert masked_rows == 6 and int(((y7 != -100).all(dim=1)).sum()) == 2, (masked_rows,)
    st7 = blend.state_dict()
    nxt = blend.next_batch(4)
    blend2 = ReplayBlend(SFTDataset(EXAMPLES, tok, seq_len=24), PackedShardDataset(shards7, 24), frac=0.25)
    blend2.load_state_dict(st7)
    again = blend2.next_batch(4)
    assert torch.equal(nxt[0], again[0]) and torch.equal(nxt[1], again[1])
    assert ReplayBlend(SFTDataset(EXAMPLES, tok, seq_len=24), PackedShardDataset(shards7, 24), frac=0.0).n_replay(8) == 0
    print("  6 SFT + 2 replay windows per batch of 8; resumed blend reproduces the next batch ✓")

    print("\n[8] OpenAssistant threads end on a reply: a dangling final prompt is trimmed, empty turns drop the thread")
    from posttrain.sft_data import _oasst_threads
    rows8 = [{"message_id": "r", "parent_id": None, "role": "prompter", "text": "hi", "lang": "en"},
             {"message_id": "a", "parent_id": "r", "role": "assistant", "text": "hello", "lang": "en", "rank": 0},
             {"message_id": "p2", "parent_id": "a", "role": "prompter", "text": "and then?", "lang": "en"},   # no reply below it
             {"message_id": "r2", "parent_id": None, "role": "prompter", "text": "empty reply below", "lang": "en"},
             {"message_id": "a2", "parent_id": "r2", "role": "assistant", "text": "   ", "lang": "en", "rank": 0}]
    th = _oasst_threads(rows8)
    assert len(th) == 1 and [m["role"] for m in th[0]["messages"]] == ["user", "assistant"], th
    print("  trailing prompt trimmed; thread with a blank reply dropped ✓")

    print("\n[9] the fine-tuning schedule: old defaults kept, and a constant-rate base can ask for a long decay")
    import argparse
    from scripts.sft import sft_train_config
    ns = lambda **k: argparse.Namespace(**{"lr": 2e-5, "warmup_frac": 0.03, "decay_frac": 0.1, "decay_shape": "cosine", **k})
    c9 = sft_train_config(ns(), 8, 4, 1_000_000, "normuon", {"cautious_wd": True, "muon_momentum": 0.9})
    assert (c9["warmup_tokens"], c9["decay_frac"], c9["decay_shape"], c9["lr"]) == (30_000, 0.1, "cosine", 2e-5), c9
    assert (c9["micro_batch"], c9["grad_accum"], c9["total_tokens"], c9["optimizer"]) == (8, 4, 1_000_000, "normuon")
    assert c9["cautious_wd"] is True and c9["muon_momentum"] == 0.9 and c9["keep_decay_start"] is False
    c9b = sft_train_config(ns(lr=2e-4, warmup_frac=0.0, decay_frac=0.5, decay_shape="linear"), 8, 4, 1_000_000, "normuon", {})
    assert (c9b["warmup_tokens"], c9b["decay_frac"], c9b["decay_shape"], c9b["lr"]) == (0, 0.5, "linear", 2e-4), c9b
    for bad in (dict(decay_frac=0.0), dict(decay_frac=1.2), dict(warmup_frac=0.7, decay_frac=0.5), dict(warmup_frac=-0.1)):
        try:
            sft_train_config(ns(**bad), 8, 4, 1_000_000, "adamw", {})
            raise AssertionError(f"accepted an impossible schedule: {bad}")
        except ValueError:
            pass
    assert "compile_modes" not in c9, "where the pretraining config names no compile modes, the trainer's own stay"
    c9c = sft_train_config(ns(), 4, 8, 1_000_000, "normuon", {"compile_modes": ["default"], "micro_batch": 4})
    assert c9c["compile_modes"] == ["default"] and c9c["compile"] is True, "the Intel-card config's compile modes must reach the fine-tuning"
    from scripts.sft import sft_batch
    assert sft_batch(None, None, {}) == (8, 4) and sft_batch(None, None, {"micro_batch": 8}) == (8, 4), "the old default: 8 windows x 4"
    assert sft_batch(None, None, {"micro_batch": 4}) == (4, 8), "a card that holds 4 windows gets 4 x 8: the same 32 a step"
    assert sft_batch(None, None, {"micro_batch": 16}) == (8, 4), "a larger pretraining micro-batch does not enlarge the fine-tuning's"
    assert sft_batch(2, None, {"micro_batch": 4}) == (2, 16) and sft_batch(None, 2, {"micro_batch": 4}) == (4, 2)
    assert sft_batch(8, 4, {"micro_batch": 4}) == (8, 4), "what is named on the command line is taken as named"
    assert sft_batch(None, None, {"micro_batch": 4, "sft_micro_batch": 2}) == (2, 16), "a config can say what fine-tuning fits"
    assert sft_batch(4, None, {"micro_batch": 4, "sft_micro_batch": 2}) == (4, 8), "and the command line still wins over it"
    from cfg import load_yaml as _load9
    _real9 = lambda name: _load9(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", name))["train"]
    assert sft_batch(None, None, _real9("ultra_pvc.yaml")) == (2, 16), "the Intel-card config: 2 windows x 16 (4 ran out of memory at 48 GB)"
    assert sft_batch(None, None, _real9("ultra_h100.yaml")) == (8, 4), "the H100 config: 8 windows x 4, as before"
    assert _real9("ultra_pvc.yaml").get("compile_modes") == ["default"]
    print("  3% warmup and a 10% cosine decay by default; 0 / 50% / linear when asked; impossible fractions refused;"
          " compile modes and the micro-batch follow the pretraining config ✓")

    print("\n[10] with no device named, a script takes an NVIDIA card, else an Intel one, else the CPU")
    import os as _os
    import train.dist as D10

    class _Cards:
        def __init__(self, there):
            self.there = there

        def is_available(self):
            return self.there

    real_cuda, had_xpu, real_xpu = torch.cuda.is_available, hasattr(torch, "xpu"), getattr(torch, "xpu", None)
    try:
        torch.cuda.is_available = lambda: True
        torch.xpu = _Cards(True)
        assert D10.pick_device() == "cuda" and D10.pick_device(None) == "cuda", "an NVIDIA card comes first"
        assert D10.pick_device("xpu:1") == "xpu:1" and D10.pick_device("cpu") == "cpu", "a device that was named is taken as named"
        torch.cuda.is_available = lambda: False
        assert D10.pick_device() == "xpu", "no NVIDIA card and an Intel one: the Intel card, not the CPU"
        torch.xpu = _Cards(False)
        assert D10.pick_device() == "cpu"
        del torch.xpu                                     # a PyTorch build that knows no Intel cards at all
        assert D10.pick_device() == "cpu"
    finally:
        torch.cuda.is_available = real_cuda
        if had_xpu:
            torch.xpu = real_xpu
        elif hasattr(torch, "xpu"):
            del torch.xpu
    root10 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    for name10 in ("sft", "dpo", "eval_suite", "eval_loss", "eval_compare"):
        src10 = open(_os.path.join(root10, "scripts", name10 + ".py"), encoding="utf-8").read()
        assert "pick_device(args.device)" in src10, f"scripts/{name10}.py must choose its device through train.dist.pick_device"
        assert 'torch.cuda.is_available() else "cpu"' not in src10, f"scripts/{name10}.py looks for NVIDIA cards only"
    print("  NVIDIA, then Intel, then the CPU; a named device wins; the chat-tuning and scoring scripts all ask the same place ✓")

    print("\n[11] the script itself, end to end on the CPU: its batch and device come from where they should")
    import json as _json
    import subprocess as _sp
    import tempfile as _tf
    d11 = _tf.mkdtemp(prefix="mgu_sft_")
    with open(_os.path.join(d11, "chat.jsonl"), "w", encoding="utf-8") as f:
        for ex in EXAMPLES:
            f.write(_json.dumps(ex) + "\n")
    with open(_os.path.join(d11, "tiny.yaml"), "w", encoding="utf-8") as f:   # JSON is valid YAML
        _json.dump({"model": {"vocab_size": tok.vocab_size, "d_model": 96, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
                              "mlp_hidden": 192, "seq_len": 64},
                    "train": {"micro_batch": 2, "compile_modes": ["default"], "optimizer": "adamw"}}, f)

    def run11(*extra):
        r = _sp.run([sys.executable, _os.path.join(root10, "scripts", "sft.py"), "--config", _os.path.join(d11, "tiny.yaml"),
                     "--tokenizer", TOK, "--data", _os.path.join(d11, "chat.jsonl"), "--epochs", "4", "--max-steps", "2", *extra],
                    cwd=root10, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
        return r.stdout + r.stderr

    o11 = run11("--out", _os.path.join(d11, "a"))
    assert "micro_batch=2/gpu grad_accum=16 total" in o11, f"a config whose cards hold 2 windows must give 2 x 16:\n{o11[-900:]}"
    assert "[sft] device=cpu " in o11 and "done at step 2" in o11, o11[-900:]
    assert f"[sft] {len(EXAMPLES):,} conversations read in a mixed order (seed 0)" in o11, o11[-900:]
    with open(_os.path.join(d11, "a", "data_order.json")) as f:
        assert _json.load(f) == {"shuffle_seed": 0}, "the run writes down the order it reads its data in"
    assert "in a mixed order (seed 0)" in run11("--out", _os.path.join(d11, "a"), "--shuffle-seed", "-1"), "a resumed run keeps its order"
    assert "read in the file's order" in run11("--out", _os.path.join(d11, "c"), "--shuffle-seed", "-1")
    o11b = run11("--out", _os.path.join(d11, "b"), "--micro-batch", "4", "--grad-accum", "2")
    assert "micro_batch=4/gpu grad_accum=2 total" in o11b, f"what the command line names wins:\n{o11b[-900:]}"
    print("  two steps through scripts/sft.py: 2 windows x 16 from the config, 4 x 2 when named, on the CPU here ✓")

    print("\n[3] model learns the assistant replies")
    ds = SFTDataset(EXAMPLES, tok, seq_len=24)
    tcfg = {"micro_batch": 8, "grad_accum": 1, "total_tokens": 24 * 8 * 200,
            "warmup_tokens": 24 * 8 * 5, "lr": 3e-3, "decay_frac": 0.1, "z_loss": 0.0,
            "autosave_minutes": 9999, "log_every": 1000}
    trainer = Trainer(m, ds, tcfg, device="cpu", out_dir=OUT, seed=0)
    for _ in range(120):
        trainer.train_step()

    def reply(user):
        prompt = tok.render_chat([{"role": "user", "content": user}], add_generation_prompt=True)
        ids = torch.tensor([tok.encode(prompt)])
        gen = generate(m, ids, max_new_tokens=8, temperature=0.0, eos_id=tok.eos_id)
        return tok.decode(gen[0, ids.shape[1]:].tolist(), skip_special=True)

    r_ping, r_hello = reply("ping"), reply("hello")
    print(f"  user 'ping'  -> assistant '{r_ping.strip()}'")
    print(f"  user 'hello' -> assistant '{r_hello.strip()}'")
    assert "pong" in r_ping and "world" in r_hello, "model did not learn the chat mapping"
    print("  learned ping->pong and hello->world ✓")

    print("\n" + "=" * 72)
    print("ALL CHECKS PASSED ✅")
    print("=" * 72)


if __name__ == "__main__":
    main()
