"""CPU test for the web UI's Ultra backend (../webui/ultra_backend.py).

Checks, on a tiny random model with the real tokenizer:
  1. load() builds the model from a weights-only file plus a YAML that has the run's options,
     refuses a YAML that lacks them, and prefers a config carried inside the file;
  2. stream() with the key/value cache writes exactly what the loop without a cache writes;
  3. the cache is really used (after the prompt, every step feeds one token);
  4. text that grows past the context window keeps going and still matches;
  5. the stop token ends the reply.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_webui_backend.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # maxgpt-ultra/
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "webui"))

import torch

import ultra_backend as ub
from model import ModelConfig, MaxGPTUltra
from tokenizer.tokenizer import UltraTokenizer

TOK = os.path.join(ROOT, "tokenizer", "maxgpt-ultra.tokenizer.json")
OPTS = dict(attn_gate=True, value_residual=True, norm_scaling=True)
YAML = """model:
  vocab_size: 49152
  d_model: 32
  n_layers: 3
  n_heads: 4
  n_kv_heads: 2
  mlp_hidden: 64
  seq_len: {seq_len}
{extra}"""
PROMPT = "The quick brown fox jumps over the lazy dog and then"


def tiny(seq_len: int) -> MaxGPTUltra:
    """A small model with large random weights: at the usual small init the greedy reply is one token
    repeated, and then no check below could tell a working cache from a broken one."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=49152, d_model=32, n_layers=3, n_heads=4, n_kv_heads=2, mlp_hidden=64,
                      seq_len=seq_len, **OPTS)
    model = MaxGPTUltra(cfg).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for w in model.parameters():
            if w.dim() >= 2:
                w.copy_(torch.randn(w.shape, generator=g) * 0.3)
    return model


class Rec:
    """The tokenizer, remembering the token ids of the reply as stream() last decoded them."""
    def __init__(self, tok):
        self.tok, self.ids = tok, []

    def encode(self, text):
        return self.tok.encode(text)

    def decode(self, ids, skip_special=False):
        self.ids = list(ids)
        return self.tok.decode(ids, skip_special=skip_special)


def say(model, tok, n, **kw):
    """One greedy reply (top_k=1 leaves a single choice, so the two loops can be compared exactly):
    its text and its token ids."""
    rec = Rec(tok)
    text = "".join(ub.stream(model, rec, PROMPT, "cpu", model.cfg.seq_len, max_new_tokens=n,
                             temperature=1.0, top_k=1, **kw))
    return text, rec.ids


def main() -> None:
    tok = UltraTokenizer(TOK)
    n_prompt = len(tok.encode(PROMPT))
    work = tempfile.mkdtemp(prefix="maxgpt_webui_test_")

    print("1. load(): the YAML must carry the run's options unless the file carries its config")
    model = tiny(64)
    full = os.path.join(work, "full.yaml")
    bare = os.path.join(work, "bare.yaml")
    with open(full, "w") as f:
        f.write(YAML.format(seq_len=64, extra="  attn_gate: true\n  value_residual: true\n  norm_scaling: true\n"))
    with open(bare, "w") as f:
        f.write(YAML.format(seq_len=64, extra=""))
    weights = os.path.join(work, "weights.pt")
    torch.save({"model": model.state_dict(), "step": 7}, weights)
    u = ub.load(weights, TOK, full, "cpu")
    assert u["step"] == 7 and u["context_window"] == 64, (u["step"], u["context_window"])
    assert u["stop_id"] == tok.specials[ub._mod().IM_END]
    try:
        ub.load(weights, TOK, bare, "cpu")
    except RuntimeError as e:
        assert "state_dict" in str(e), str(e)[:200]
    else:
        raise AssertionError("a YAML without the run's options loaded a model that has them")
    with_cfg = os.path.join(work, "with_cfg.pt")
    torch.save({"model": model.state_dict(), "step": 9, "model_cfg": dict(model.cfg.__dict__)}, with_cfg)
    assert ub.load(with_cfg, TOK, bare, "cpu")["step"] == 9
    print("   ok")

    print("2. stream(): the cached loop writes what the loop without a cache writes")
    cached, cached_ids = say(model, tok, 40)
    plain, plain_ids = say(model, tok, 40, use_cache=False)
    assert len(cached_ids) == 40 and cached_ids == plain_ids and cached == plain, (cached_ids, plain_ids)
    assert len(set(cached_ids)) >= 10, f"only {len(set(cached_ids))} different tokens: too little to compare"
    print(f"   ok ({len(cached_ids)} tokens, {len(set(cached_ids))} different)")

    print("3. the cache is used: the prompt once, then one token a step")
    seen = []
    inner = model.forward

    def spy(idx, *a, **kw):
        seen.append((idx.size(1), kw.get("past") is not None))
        return inner(idx, *a, **kw)

    model.forward = spy
    say(model, tok, 12)
    model.forward = inner
    assert seen[0] == (n_prompt, False), seen[:2]
    assert seen[1:] == [(1, True)] * 11, seen
    print(f"   ok ({seen[0][0]} tokens first, then {len(seen) - 1} single tokens)")

    print("4. past the context window: no crash, same text")
    small = tiny(n_prompt + 6)
    cached, cached_ids = say(small, tok, 20)
    plain, plain_ids = say(small, tok, 20, use_cache=False)
    assert n_prompt + len(cached_ids) > small.cfg.seq_len, "the reply never left the window: the check is empty"
    assert len(cached_ids) == 20 and cached_ids == plain_ids and cached == plain, (cached_ids, plain_ids)
    print(f"   ok (window {small.cfg.seq_len}, text {n_prompt + len(cached_ids)} tokens)")

    print("5. the stop token ends the reply")
    _, ids = say(model, tok, 40)
    firsts = [i for i in range(1, len(ids)) if ids[i] not in ids[:i]]
    assert firsts, "the reply is one token repeated: no token to stop on"
    k = firsts[-1]                                   # the last token that appears for the first time
    stopped, stopped_ids = say(model, tok, 40, stop_id=ids[k])
    assert stopped_ids == ids[:k] and stopped == tok.decode(ids[:k], skip_special=True), (stopped_ids, ids[:k])
    print(f"   ok (stopped after {k} of {len(ids)} tokens)")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
