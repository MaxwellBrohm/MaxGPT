"""CPU test for the web UI's Ultra backend (../webui/ultra_backend.py).

Checks, on a tiny random model with the real tokenizer:
  1. load() builds the model from a weights-only file plus a YAML that has the run's options,
     refuses a YAML that lacks them, and prefers a config carried inside the file;
  2. stream() with the key/value cache writes exactly what the loop without a cache writes;
  3. the cache is really used (after the prompt, every step feeds one token);
  4. text that grows past the context window keeps going and still matches;
  5. the stop token ends the reply;
  6. the store of loaded models (../webui/model_store.py) never loads twice for the same selection,
     lets go of models that are no longer selected, and refuses a selection too big for the machine;
  7. a model the store lets go has its weights emptied, even while something still points at it;
  8. the text given to the model starts with the start-of-text token, the repetition penalty reads
     only the reply, and a system message leads the conversation and is never trimmed away;
  9. the older models (../webui/legacy_backend.py): the prompt ends with "ASSISTANT: ", old turns are
     dropped to fit, the repetition penalty reads only the reply, and "USER:" ends the reply;
 10. each older model's own sample.py (../maxgpt-1, -2, -3) follows the same two rules.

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
        self.tok, self.ids, self.bos_id = tok, [], tok.bos_id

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
    assert seen[0] == (n_prompt + 1, False), seen[:2]      # the prompt and the start-of-text token before it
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

    print("6. the model store: a click never loads again, unselected models are let go")
    from model_store import LoadedModel, ModelStore, dispose, fits
    freed, made, emptied = [], [], []
    store = ModelStore(release=lambda: freed.append(1), dispose=emptied.append)

    def loader(n):
        def run():
            made.append(n)
            return object()
        return run

    six = ["m1", "m2", "m3", "m4", "m5", "m6"]
    first = {n: store.get(n, loader(n)) for n in six}
    for _ in range(5):                               # five more clicks with the same six selected
        again = {n: store.get(n, loader(n)) for n in six}
        assert all(again[n] is first[n] for n in six), "a click handed back a different model"
    assert made == six and store.loads == 6, (made, store.loads)
    n_freed = len(freed)
    assert store.keep_only(six) == [] and len(freed) == n_freed, "nothing was dropped, so nothing to free"
    assert emptied == [], "a kept model was emptied"
    gone = store.keep_only(["m2", "m5"])
    assert sorted(gone) == ["m1", "m3", "m4", "m6"] and sorted(store.names()) == ["m2", "m5"], (gone, store.names())
    assert len(emptied) == 4 and all(any(e is first[n] for e in emptied) for n in gone), "every dropped model is emptied"
    assert not any(e is first["m2"] or e is first["m5"] for e in emptied), "a kept model was emptied"
    assert len(freed) == n_freed + 1, "dropping models must empty the device's memory cache"
    assert store.get("m2", loader("m2")) is first["m2"] and store.loads == 6
    assert store.get("m1", loader("m1")) is not first["m1"] and store.loads == 7
    gb = 1024 ** 3
    ok, need = fits([23e6, 110e6, 235e6, 235e6, 113e6, 1.1e9], 24 * gb)
    assert ok and 7.0 < need < 7.6, (ok, need)
    ok, need = fits([1.1e9] * 4, 24 * gb)
    assert not ok and 17 < need < 18, (ok, need)
    assert fits([1.1e9] * 4, 0)[0], "memory size unknown: do not refuse"
    print(f"   ok (6 loads for 36 requests; {len(gone)} dropped and freed)")

    print("7. a dropped model's weights are gone even while something still points at it")
    real = ModelStore(dispose=dispose)
    kept = real.get("a", lambda: LoadedModel("a", tiny(16), tok, 16, "cpu", 1))
    held = real.get("b", lambda: LoadedModel("b", tiny(16), tok, 16, "cpu", 1))   # `held` stands for an old run's variable
    module = held.model
    before = sum(t.numel() for t in module.parameters())
    assert before > 1_000_000
    assert real.keep_only(["a"]) == ["b"]
    assert held.model is None and sum(t.numel() for t in list(module.parameters()) + list(module.buffers())) == 0
    assert sum(t.numel() for t in kept.model.parameters()) == before, "the kept model lost its weights"
    assert say(kept.model, tok, 5)[1], "the kept model no longer writes"
    print(f"   ok ({before:,} values emptied, the kept model still writes)")

    print("8. the text starts with the start-of-text token; the repetition penalty reads the reply only")
    from tokenizer.tokenizer import END
    pids = tok.encode(PROMPT)
    X, Z = pids[2], pids[4]                                  # two tokens of the prompt
    assert X != Z
    Y = next(i for i in range(1000, 2000) if i not in pids)  # a token that is not in it

    class Stub:
        """A fake model that always prefers X, then Z, then Y."""
        def __init__(self):
            self.seen = []

        def __call__(self, idx, past=None, use_cache=False):
            self.seen.append(idx[0].tolist())
            logits = torch.zeros(1, idx.size(1), 49152)
            logits[..., X], logits[..., Z], logits[..., Y] = 2.0, 1.95, 1.9
            return logits, ("cache",)

    def run(text, **kw):
        stub, rec = Stub(), Rec(tok)
        list(ub.stream(stub, rec, text, "cpu", 64, max_new_tokens=4, temperature=1.0, top_k=1, **kw))
        return stub.seen, rec.ids

    seen, ids = run(PROMPT, repetition_penalty=1.2)
    assert seen[0] == [tok.bos_id] + pids, "the start-of-text token must come first, once"
    # X and Z are in the prompt, and that must not count against them: X comes first (2.0). Then X
    # is in the reply and drops to 2.0 / 1.2 = 1.67, so Z (1.95) is next; a penalty that read the
    # prompt would have Z at 1.63 and pick Y here. Then Z is in the reply too (1.63): Y (1.9). Then
    # all three are penalized and X (1.67) leads again.
    assert ids == [X, Z, Y, X], (ids, X, Z, Y)
    seen, _ = run(END + PROMPT, repetition_penalty=1.2)
    assert seen[0] == [tok.bos_id] + pids, "a prompt that already starts with the token gets no second one"
    assert run(PROMPT, repetition_penalty=1.0)[1] == [X, X, X, X]
    plain, _ = ub.render_chatml([], "hi", tok, 64, 8)
    told, _ = ub.render_chatml([{"user": "a", "assistant": "b"}], "hi", tok, 64, 8, system="You are Z.")
    assert "system" not in plain and told.startswith("<|im_start|>system\nYou are Z.<|im_end|>\n<|im_start|>user\n"), told[:80]
    crowded, dropped = ub.render_chatml([{"user": "a " * 40, "assistant": "b " * 40}] * 3, "hi", tok, 64, 8, system="You are Z.")
    assert dropped == 3 and crowded.startswith("<|im_start|>system\nYou are Z."), "the system message is never dropped"
    print("   ok (reply ids X, Z, Y, X; the system message leads and survives trimming)")

    print("9. the older models: the prompt ends with 'ASSISTANT: ', the penalty reads the reply, 'USER:' ends it")
    import legacy_backend as lb
    assert lb.render([], "hi") == "USER: hi\nASSISTANT: "
    assert lb.render([{"user": "a", "assistant": "b"}], "c") == "USER: a\nASSISTANT: b\nUSER: c\nASSISTANT: "

    class Chars:
        """A tokenizer of single characters."""
        def encode(self, text):
            return [ord(c) for c in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    # a turn is 79 characters and the last part 20: with room for 100, one of three old turns stays
    prompt, dropped = lb.render_chat([{"user": "x" * 30, "assistant": "y" * 30}] * 3, "hi", Chars(), 120, 20)
    assert dropped == 2 and len(prompt) == 99 and prompt.endswith("USER: hi\nASSISTANT: "), (dropped, len(prompt))

    class Prefers:
        """A fake model that always scores a, then b, then c highest."""
        def __call__(self, idx):
            logits = torch.zeros(1, idx.size(1), 256)
            logits[..., ord("a")], logits[..., ord("b")], logits[..., ord("c")] = 2.0, 1.95, 1.9
            return logits, None

    # a and b are in the prompt and c is not: the same reasoning as in check 8 gives a, b, c, a
    out = "".join(lb.stream(Prefers(), Chars(), "USER: ab\nASSISTANT: ", "cpu", 64, max_new_tokens=4,
                            temperature=1.0, top_k=1, repetition_penalty=1.2))
    assert out == "abca", out

    class Spells:
        """A fake model that writes a fixed text, one character a step."""
        def __init__(self, text):
            self.text, self.i = text, 0

        def __call__(self, idx):
            logits = torch.zeros(1, idx.size(1), 256)
            logits[..., ord(self.text[self.i])] = 5.0
            self.i += 1
            return logits, None

    model9 = Spells("ok\nUSER: never shown")
    pieces = list(lb.stream(model9, Chars(), "USER: q\nASSISTANT: ", "cpu", 64, max_new_tokens=20,
                            temperature=1.0, top_k=1, repetition_penalty=1.0))
    assert "".join(pieces) == "ok\n" and model9.i == len("ok\nUSER:"), (pieces, model9.i)
    print("   ok (reply 'abca'; stopped at 'USER:' after 'ok')")

    print("10. the older models' own sample.py: the same prompt ending and the same penalty rule")
    import subprocess
    probe = r'''
import torch, sample
class Chars:
    def encode(self, text): return [ord(c) for c in text]
    def decode(self, ids): return "".join(chr(i) for i in ids)
class Prefers:
    context_window = 64
    def eval(self): return self
    def __call__(self, idx):
        logits = torch.zeros(1, idx.size(1), 256)
        logits[..., ord("a")], logits[..., ord("b")], logits[..., ord("c")] = 2.0, 1.95, 1.9
        return logits, None
text = sample.generate(Prefers(), Chars(), "USER: ab\\nASSISTANT: ", 4, 1.0, 1, "cpu", repetition_penalty=1.2)
print("REPLY=" + text[-4:])
'''
    family = os.path.dirname(ROOT)
    for folder in ("maxgpt-1", "maxgpt-2", "maxgpt-3"):
        source = open(os.path.join(family, folder, "sample.py"), encoding="utf-8").read()
        assert 'prompt = f"USER: {user_input}\\nASSISTANT: "' in source, f"{folder}/sample.py: the prompt must end with a space"
        assert '\\nASSISTANT:"' not in source, f"{folder}/sample.py still builds a prompt without the space"
        if folder == "maxgpt-1":
            continue                                  # MaxGPT-1's script has no repetition penalty
        r = subprocess.run([sys.executable, "-c", probe], cwd=os.path.join(family, folder), capture_output=True, text=True)
        assert "REPLY=abca" in r.stdout, (folder, r.stdout[-200:], r.stderr[-400:])
    print("   ok (three scripts end the prompt with the space; MaxGPT-2 and 3 reply 'abca')")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
