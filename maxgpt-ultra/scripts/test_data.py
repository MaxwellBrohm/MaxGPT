"""End-to-end smoke test for the data pipeline (no network).

sample text -> tiny tokenizer -> tokenize_to_shards (small shards) -> PackedShardDataset.
Verifies: shard/meta correctness, batch shapes, the next-token shift (y == x shifted),
EOT separators present, and exact resume from a saved position.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_data.py
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/

import numpy as np
import torch

from tokenizer.tokenizer import train_tokenizer, UltraTokenizer
from data.prepare import tokenize_to_shards
from data.loader import PackedShardDataset

TOK = "/tmp/maxgpt_ultra_data_tok.json"
SHARDS = "/tmp/maxgpt_ultra_shards"

DOCS = [
    "The quick brown fox jumps over the lazy dog and then keeps on running for miles.",
    "In 2026 a high schooler trained a language model from scratch on a single GPU.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # 5",
    "Transformers attend to every token in parallel, which is why they train efficiently.",
    "Café, naïve, Zürich, 北京, 🚀 - byte-level tokenization handles all of it losslessly.",
] * 60


def main() -> None:
    print("=" * 72)
    print("MaxGPT-Ultra data-pipeline smoke test")
    print("=" * 72)

    print("\n[setup] tiny tokenizer + shards")
    train_tokenizer(iter(DOCS), vocab_size=1500, out_path=TOK)
    tok = UltraTokenizer(TOK)
    meta = tokenize_to_shards(DOCS, tok, SHARDS, shard_size=512)  # tiny shards -> several files
    print(f"  total_tokens={meta['total_tokens']}  shards={len(meta['shards'])}  eot_id={meta['eot_id']}")
    assert len(meta["shards"]) > 1, "expected multiple shards with shard_size=512"
    assert meta["total_tokens"] == sum(s["tokens"] for s in meta["shards"])

    print("\n[1] batch shapes + next-token shift")
    seq_len = 32
    ds = PackedShardDataset(SHARDS, seq_len)
    x, y = ds.next_batch(batch_size=4)
    assert x.shape == (4, seq_len) and y.shape == (4, seq_len), (x.shape, y.shape)
    assert x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1]), "y must be x shifted by one token"
    print(f"  x={tuple(x.shape)} y={tuple(y.shape)} dtype={x.dtype}; shift relation holds ✓")

    print("\n[2] EOT separators are present in the stream")
    flat = ds._read(0, min(ds.total, 4000))
    assert (flat == meta["eot_id"]).any(), "no EOT markers found between documents"
    print(f"  found EOT (id {meta['eot_id']}) separating documents ✓")

    print("\n[3] exact resume from a saved position")
    ds.pos = 0
    ds.epoch = 0
    _ = ds.next_batch(3)               # advance a few batches
    _ = ds.next_batch(3)
    state = ds.state_dict()
    expract_x, expract_y = ds.next_batch(2)   # the batch we expect after resuming

    ds2 = PackedShardDataset(SHARDS, seq_len)
    ds2.load_state_dict(state)
    got_x, got_y = ds2.next_batch(2)
    assert torch.equal(expract_x, got_x) and torch.equal(expract_y, got_y), "resume mismatch"
    print(f"  resumed from pos={state['pos']} and reproduced the exact next batch ✓")

    print("\n[4] wraparound past end of data is seamless")
    ds3 = PackedShardDataset(SHARDS, seq_len)
    ds3.pos = ds3.total - seq_len // 2     # force a window that crosses the end
    xw, yw = ds3.next_batch(1)
    assert xw.shape == (1, seq_len) and torch.isfinite(xw.float()).all()
    assert ds3.epoch == 1, "epoch should have ticked over after wraparound"
    print(f"  window across the end read cleanly; epoch -> {ds3.epoch} ✓")

    print("\n[5] shard build: crash in the middle of an encode chunk + resume is byte-identical")
    import glob, json as _json, shutil

    class FakeStream:                       # a resumable doc source, like the real MixedStream
        def __init__(self, docs, crash_after=None):
            self.docs, self.i, self.crash_after = docs, 0, crash_after

        def __iter__(self):
            while self.i < len(self.docs):
                if self.crash_after is not None and self.i >= self.crash_after:
                    raise RuntimeError("simulated crash")
                d = self.docs[self.i]
                self.i += 1
                yield (d, "fake")

        def state_dict(self):
            return {"i": self.i}

        def load_state_dict(self, st):
            self.i = int(st["i"])

    docs5 = [f"doc {i}: " + " ".join(DOCS[(i * 7 + k) % len(DOCS)] for k in range(1 + i % 3)) for i in range(300)]

    def build(out, stream):
        shutil.rmtree(out, ignore_errors=True)
        # shard_size small and batch_docs large, so shard boundaries fall INSIDE encode chunks
        return tokenize_to_shards(stream, tok, out, shard_size=700, batch_docs=32)

    def shard_bytes(out):
        return b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(out, "shard_*.bin"))))

    ref = build(SHARDS + "_ref", FakeStream(docs5))
    out5 = SHARDS + "_crash"
    try:
        build(out5, FakeStream(docs5, crash_after=150))
        raise AssertionError("the simulated crash did not fire")
    except RuntimeError:
        pass
    prog = _json.load(open(os.path.join(out5, "progress.json")))
    assert len(prog["pending"]) > 1, "expected several pulled-but-unwritten docs pending mid-chunk"
    resumed = tokenize_to_shards(FakeStream(docs5), tok, out5, shard_size=700, batch_docs=32)
    assert resumed["total_tokens"] == ref["total_tokens"], (resumed["total_tokens"], ref["total_tokens"])
    assert shard_bytes(out5) == shard_bytes(SHARDS + "_ref"), "resumed build differs from the uninterrupted one"
    assert not os.path.exists(os.path.join(out5, "progress.json")), "finished build should drop progress.json"
    print(f"  {len(prog['pending'])} docs were pending at the crash; resumed build identical "
          f"({ref['total_tokens']} tokens, {len(ref['shards'])} shards) ✓")

    print("\n[6] many shards: lazy memmaps stay under the open-file cap and read the same bytes")
    import json as _json2
    many = SHARDS + "_many"
    shutil.rmtree(many, ignore_errors=True); os.makedirs(many)
    rows, expect = [], []
    for i in range(40):
        a = np.arange(i * 100, i * 100 + 50 + i, dtype=np.uint16)        # distinct, varying lengths
        a.tofile(os.path.join(many, f"shard_{i:05d}.bin")); rows.append({"name": f"shard_{i:05d}.bin", "tokens": int(len(a))}); expect.append(a)
    _json2.dump({"dtype": "uint16", "eot_id": 1, "shards": rows, "total_tokens": int(sum(len(a) for a in expect))}, open(os.path.join(many, "meta.json"), "w"))
    dm = PackedShardDataset(many, 64)
    flat = np.concatenate(expect)
    got = dm._read(0, len(flat))
    assert np.array_equal(got, flat), "lazy reads differ from the concatenated shards"
    assert len(dm._open) <= PackedShardDataset.MAX_OPEN, len(dm._open)
    # a resume position deep in the stream, spanning a shard boundary
    pos = int(dm.cum[17]) - 5
    assert np.array_equal(dm._read(pos, 20), flat[pos:pos + 20])
    print(f"  40 shards read exactly with {len(dm._open)} files open (cap {PackedShardDataset.MAX_OPEN}) ✓")

    print("\n[7] local jsonl source (chat rendered as ChatML) streams and resumes exactly")
    from data.prepare import MixedStream, LocalJsonlSource
    from tokenizer.tokenizer import IM_START, IM_END
    cj = SHARDS + "_chat.jsonl"
    with open(cj, "w", encoding="utf-8") as f:
        for i in range(30):
            f.write(_json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}) + "\n")
        f.write("\n")                                     # a blank line must be skipped, not crash
    spec = [{"local": cj, "name": "chat", "render": "chatml", "weight": 1.0}]
    full = [t for t, src in MixedStream(spec, seed=0)]
    assert len(full) == 30 and full[3] == f"{IM_START}user\nq3{IM_END}\n{IM_START}assistant\na3{IM_END}\n", full[3]
    ms = MixedStream(spec, seed=0)
    it = iter(ms)
    first = [next(it) for _ in range(12)]
    state = ms.state_dict()
    ms2 = MixedStream(spec, seed=0)
    ms2.load_state_dict(state)
    rest = [t for t, _ in ms2]
    assert [t for t, _ in first] + rest == full, "resume from a saved state changed the stream"
    print(f"  30 chats rendered; resume after 12 reproduces the remaining 18 exactly ✓")

    print("\n[8] the mix holds in TOKENS, not documents (long vs short docs, unequal chars/token)")
    # source "long": 1200-2900-char docs at 2-4 chars/token (~300-1450 tokens each); source "short":
    # 20-79-char docs at 6-10 chars/token (2-13 tokens). Sizes and chars/token vary per document, as
    # real data does, so the mixer's in-flight estimates differ from the reported counts (which is
    # what makes the resume check in [9] sensitive to the order of report vs pull). Weights 0.6/0.4 by
    # tokens. Picking documents by weight would give long ~99.6% of the tokens; picking by
    # characters (no feedback) ~83%; by tokens 60%.
    lj, sj = SHARDS + "_long.jsonl", SHARDS + "_short.jsonl"
    with open(lj, "w") as f:
        for i in range(300):
            f.write(_json.dumps({"text": "a" * (1200 + (i * 37) % 1700)}) + "\n")
    with open(sj, "w") as f:
        for i in range(40000):
            f.write(_json.dumps({"text": "b" * (20 + (i * 7) % 60)}) + "\n")
    spec8 = [{"local": lj, "name": "long", "weight": 0.6}, {"local": sj, "name": "short", "weight": 0.4}]

    class FakeTok:                                    # chars/token depends on the doc: 2-4 for "a...", 6-10 for "b..."
        eos_id = 0

        def encode_batch(self, texts):
            return [[1] * (len(t) // ((2 + len(t) % 3) if t[:1] == "a" else (6 + len(t) % 5))) for t in texts]

    fake = FakeTok()
    ms8 = MixedStream(spec8, seed=0)
    seq, served = [], {"long": 0, "short": 0}
    for text, src in ms8:                             # immediate feedback, as the writer gives per chunk
        n = len(fake.encode_batch([text])[0]) + 1
        ms8.report(src, len(text), n)
        served[src] += n
        seq.append(src)
        if sum(served.values()) >= 120_000:
            break
    share = served["long"] / sum(served.values())
    assert abs(share - 0.6) < 0.02, f"long-doc token share {share:.3f}, wanted 0.60"
    assert seq[:1000].count("long") >= 5, "sources must interleave, not run one source dry first"
    print(f"  long-doc source got {100*share:.1f}% of tokens (target 60%) from {seq.count('long')} of "
          f"{len(seq)} docs; interleaved ✓")

    print("\n[9] MixedStream through the shard writer: shares hold, crash mid-build resumes byte-identical")

    class CrashingStream(MixedStream):                # the real mixer, dying after `crash_after` docs
        def __init__(self, *a, crash_after=None, **k):
            super().__init__(*a, **k)
            self.crash_after, self.n = crash_after, 0

        def __iter__(self):
            for item in super().__iter__():
                if self.crash_after is not None and self.n >= self.crash_after:
                    raise RuntimeError("simulated crash")
                self.n += 1
                yield item

    def build9(out, stream):
        return tokenize_to_shards(stream, fake, out, shard_size=5000, batch_docs=32, max_tokens=120_000)

    ref9 = SHARDS + "_mix_ref"; shutil.rmtree(ref9, ignore_errors=True)
    r9 = build9(ref9, MixedStream(spec8, seed=0))
    share9 = r9["by_source"]["long"] / r9["total_tokens"]
    assert abs(share9 - 0.6) < 0.02, f"writer-fed share {share9:.3f}, wanted 0.60 (is report() wired?)"
    out9 = SHARDS + "_mix_crash"; shutil.rmtree(out9, ignore_errors=True)
    try:
        build9(out9, CrashingStream(spec8, seed=0, crash_after=3000))
        raise AssertionError("the simulated crash did not fire")
    except RuntimeError:
        pass
    prog9 = _json.load(open(os.path.join(out9, "progress.json")))
    assert prog9["pending"] and prog9["stream"].get("rep_tokens"), "checkpoint must carry pending docs + token accounting"
    res9 = build9(out9, MixedStream(spec8, seed=0))
    assert res9["by_source"] == r9["by_source"], (res9["by_source"], r9["by_source"])
    assert shard_bytes(out9) == shard_bytes(ref9), "resumed mixed build differs from the uninterrupted one"
    print(f"  {100*share9:.1f}% long via the writer; crashed at doc 3000 with {len(prog9['pending'])} pending, "
          f"resumed build identical ({r9['total_tokens']} tokens, {len(r9['shards'])} shards) ✓")

    print("\n[10] a small source repeats for its epochs, then runs dry; resume inside a pass is exact")
    aj, bj = SHARDS + "_epochA.jsonl", SHARDS + "_epochB.jsonl"
    with open(aj, "w") as f:
        for i in range(5):
            f.write(_json.dumps({"text": f"A{i} " + "a" * 40}) + "\n")
    with open(bj, "w") as f:
        for i in range(40):
            f.write(_json.dumps({"text": f"B{i:02d} " + "b" * 40}) + "\n")
    spec10 = [{"local": aj, "name": "A", "weight": 0.5, "epochs": 3}, {"local": bj, "name": "B", "weight": 0.5}]
    full = [(t, s) for t, s in MixedStream(spec10, seed=0)]
    a_docs = [t[:2] for t, s in full if s == "A"]
    assert a_docs == [f"A{i}" for i in range(5)] * 3, (len(a_docs), a_docs[:8])
    assert sum(1 for _, s in full if s == "B") == 40
    ms = MixedStream(spec10, seed=0)
    it = iter(ms)
    first = [next(it) for _ in range(6)]           # A is 3 docs into its FIRST pass here
    st = ms.state_dict()
    ms2 = MixedStream(spec10, seed=0)
    ms2.load_state_dict(st)
    rest = [(t, s) for t, s in ms2]
    assert first + rest == full, "resume changed the stream across the pass boundaries"
    assert sorted(ms2.exhausted()) == [("A", 3), ("B", 1)], ms2.exhausted()
    ms3 = MixedStream(spec10, seed=0)
    it3 = iter(ms3)
    first3 = [next(it3) for _ in range(14)]        # A is 2 docs into its SECOND pass here
    st3 = ms3.state_dict()
    assert [d for d in st3["sources"] if d["name"] == "A"][0]["epoch"] == 1, st3["sources"]
    ms4 = MixedStream(spec10, seed=0)
    ms4.load_state_dict(st3)
    assert first3 + [(t, s) for t, s in ms4] == full, "resume inside the second pass changed the stream"
    print(f"  A (5 docs, epochs=3) yielded 15 docs in order, B 40; resumed after 6 docs -> identical; "
          f"exhausted: {sorted(ms2.exhausted())} ✓")

    print("\n[11] anneal_check rejects a build whose small sources ran dry, accepts a good one")
    from scripts.anneal_check import check as anneal_check
    def fake_meta(d, chat, csn, total=6_000_000_000, shards=61):
        os.makedirs(d, exist_ok=True)
        rest = 1.0 - chat - csn
        bs = {"finemath-4plus": rest * 0.55, "stack-smol-xl-nonpython": rest * 0.28, "infiwebmath-4plus": rest * 0.17,
              "chat-sft": chat, "csn-java": csn * 0.5, "csn-php": csn * 0.5}
        _json.dump({"total_tokens": total, "shards": [{"name": f"s{i}", "tokens": 1} for i in range(shards)],
                    "by_source": {k: int(v * total) for k, v in bs.items()}}, open(os.path.join(d, "meta.json"), "w"))
    v2 = SHARDS + "_meta_v2"; fake_meta(v2, chat=0.021, csn=0.047)          # the real v2 numbers
    ok, line = anneal_check(v2, 5.9e9, 4.0, 6.0)
    assert not ok and "chat 2.1%" in line and "csn 4.7%" in line, line
    v3 = SHARDS + "_meta_v3"; fake_meta(v3, chat=0.063, csn=0.093)
    ok, line = anneal_check(v3, 5.9e9, 4.0, 6.0)
    assert ok and line.startswith("OK"), line
    short = SHARDS + "_meta_short"; fake_meta(short, chat=0.063, csn=0.093, total=4_000_000_000)
    assert not anneal_check(short, 5.9e9, 4.0, 6.0)[0], "a build under the token budget must be rejected"
    assert not anneal_check(SHARDS + "_no_such_dir", 5.9e9, 4.0, 6.0)[0]
    print("  v2-like shares rejected (chat 2.1%, csn 4.7%); v3-like accepted; short budget + missing meta rejected ✓")

    print("\n[12] files read in turn + score filter + local sources root: mixed languages, low scores dropped, exact resume")
    import data.prepare as DP
    root12 = SHARDS + "_srcroot"
    shutil.rmtree(root12, ignore_errors=True)
    d12 = os.path.join(root12, "fake", "code", "default"); os.makedirs(d12)
    layout = {"part-0.jsonl": [("A0", 3), ("A1", 2), ("A2", 4)],          # one "language" per file, like the real set
              "part-1.jsonl": [("B0", 2), ("B1", 3)],
              "part-2.jsonl": [("C0", 3), ("C1", 3), ("C2", 3), ("C3", 2)]}
    for fn, rows in layout.items():
        with open(os.path.join(d12, fn), "w") as f:
            for name, score in rows:
                f.write(_json.dumps({"text": name + " body", "int_score": score}) + "\n")
    spec12 = [{"path": "fake/code", "label": "code", "interleave_files": "*.jsonl", "min": {"int_score": 3}, "weight": 1.0}]
    # the record a finished download leaves; a strict build refuses a folder without one (see [15])
    DP.write_fetch_record(spec12[0], root12, [(fn, os.path.getsize(os.path.join(d12, fn))) for fn in layout])
    ms12 = MixedStream(spec12, seed=0, sources_root=root12, strict=True)
    got12 = [t.split()[0] for t, _ in ms12]
    # raw turn order: A0 B0 C0 A1 B1 C1 A2 (B dry) C2 (A dry) C3; rows scored 2 (B0, A1, C3) are dropped
    assert got12 == ["A0", "C0", "B1", "C1", "A2", "C2"], got12
    assert ms12.positions() == {"code": 9}, ms12.positions()           # rows DRAWN, filtered ones included
    ms12b = MixedStream(spec12, seed=0, sources_root=root12, strict=True)
    it12 = iter(ms12b)
    head12 = [next(it12)[0].split()[0] for _ in range(3)]
    st12 = ms12b.state_dict()
    ms12c = MixedStream(spec12, seed=0, sources_root=root12, strict=True)
    ms12c.load_state_dict(st12)
    assert head12 + [t.split()[0] for t, _ in ms12c] == got12, "resume inside the interleaved stream changed it"
    real_open = DP.open_hf_source
    DP.open_hf_source = lambda spec, root=None, **kw: (_ for _ in ()).throw(ConnectionError("no network in this test"))
    try:
        bad_spec = [{"path": "fake/missing", "weight": 0.5}, {"local": cj, "name": "chat", "render": "chatml", "weight": 0.5}]
        try:
            list(MixedStream(bad_spec, seed=0, strict=True))
            raise AssertionError("strict mode must refuse to build without a source")
        except RuntimeError as e:
            assert "fake/missing" in str(e), e
        assert len(list(MixedStream(bad_spec, seed=0, strict=False))) == 30, "non-strict mode skips the source and carries on"
    finally:
        DP.open_hf_source = real_open
    print(f"  order {got12}; 9 rows drawn; resume after 3 identical; strict refuses a missing source ✓")

    print("\n[13] a later build continues each stream after the rows the first build drew (no document twice)")
    wj = SHARDS + "_wiki.jsonl"
    with open(wj, "w") as f:
        for i in range(12):
            f.write(_json.dumps({"text": f"W{i:02d} wiki body"}) + "\n")
    main13 = [{"local": wj, "name": "wiki", "weight": 0.5},
              {"path": "fake/code", "label": "code", "interleave_files": "*.jsonl", "weight": 0.5}]

    class Recording(MixedStream):                    # remembers every document it hands out
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.seen = []

        def __iter__(self):
            for item in super().__iter__():
                self.seen.append(item[0].split()[0])
                yield item

    out13 = SHARDS + "_cont_main"; shutil.rmtree(out13, ignore_errors=True)
    rec = Recording(main13, seed=0, sources_root=root12, strict=True)
    m13 = tokenize_to_shards(rec, fake, out13, shard_size=5000, batch_docs=2, max_tokens=14)
    assert 0 < len(rec.seen) < 21, f"the first build must stop partway ({len(rec.seen)} of 21 docs drawn)"
    assert set(m13["rows_by_source"]) == {"wiki", "code"} and sum(m13["rows_by_source"].values()) == len(rec.seen), m13["rows_by_source"]
    later = DP.apply_continuation([{"local": wj, "name": "wiki2", "after": "wiki", "weight": 0.5},
                                   {"path": "fake/code", "label": "code2", "interleave_files": "*.jsonl", "after": "code", "weight": 0.5}],
                                  m13["rows_by_source"])
    rest13 = [t.split()[0] for t, _ in MixedStream(later, seed=1, sources_root=root12, strict=True)]
    everything = {f"W{i:02d}" for i in range(12)} | {n for rows in layout.values() for n, _ in rows}
    assert not set(rest13) & set(rec.seen), f"repeated documents: {sorted(set(rest13) & set(rec.seen))}"
    assert set(rest13) | set(rec.seen) == everything and len(rest13) + len(rec.seen) == 21, "a document was lost or doubled"
    assert DP.apply_continuation([{"local": wj, "name": "x", "after": "nope", "weight": 1.0}], m13["rows_by_source"])[0].get("skip") is None
    # the row counts survive a crash and resume of the first build (they ride in progress.json)
    ref13, crash13 = SHARDS + "_cont_ref", SHARDS + "_cont_crash"
    shutil.rmtree(ref13, ignore_errors=True); shutil.rmtree(crash13, ignore_errors=True)
    mk13 = lambda cls=MixedStream, **k: cls(main13, seed=0, sources_root=root12, strict=True, **k)
    whole = tokenize_to_shards(mk13(), fake, ref13, shard_size=6, batch_docs=2)
    try:
        tokenize_to_shards(mk13(CrashingStream, crash_after=11), fake, crash13, shard_size=6, batch_docs=2)
        raise AssertionError("the simulated crash did not fire")
    except RuntimeError:
        pass
    assert os.path.exists(os.path.join(crash13, "progress.json")), "the crashed build should have checkpointed"
    again = tokenize_to_shards(mk13(), fake, crash13, shard_size=6, batch_docs=2)
    assert again["rows_by_source"] == whole["rows_by_source"] == {"wiki": 12, "code": 9}, (again["rows_by_source"], whole["rows_by_source"])
    print(f"  first build drew {len(rec.seen)} docs ({m13['rows_by_source']}); the continuation read the other {len(rest13)}, none twice ✓")

    print("\n[14] download planning: enough files for a source's share, everything for interleaved sources")
    from scripts.fetch_sources import choose_files, need_bytes
    files14 = [("a", 40), ("b", 40), ("c", 40), ("d", 40)]
    assert choose_files(files14, 1) == files14[:1] and choose_files(files14, 80) == files14[:2]
    assert choose_files(files14, 81) == files14[:3] and choose_files(files14, 10**9) == files14
    assert choose_files(files14, None) == files14 and choose_files([], 50) == []
    assert need_bytes({"weight": 0.25}, 1000, bytes_per_token=2.0, margin=1.5) == 750.0
    assert need_bytes({"weight": 0.25, "bytes_per_token": 4.0}, 1000, bytes_per_token=2.0, margin=1.5) == 1500.0
    assert need_bytes({"weight": 0.1, "interleave_files": "*.gz"}, 1000) is None and need_bytes({"weight": 0.1, "fetch": "all"}, 1000) is None
    for mix_name, mix in DP.MIXES.items():
        assert abs(sum(x["weight"] for x in mix) - 1.0) < 1e-9, mix_name
        labels = [DP.source_name(x) for x in mix]
        assert len(labels) == len(set(labels)), f"{mix_name}: two sources share a label {labels}"
    pre_labels = {DP.source_name(x) for x in DP.PRETRAIN_MIX}
    assert all(x["after"] in pre_labels for x in DP.ANNEAL_MIX if x.get("after")), "an anneal source continues a label the pretrain mix does not have"
    print("  file prefixes, per-source allowances, mix weights sum to 1, labels unique, anneal continues real labels ✓")

    print("\n[15] a downloaded source is read only if its download finished and the folder still matches the record")
    from scripts.fetch_sources import record_downloads
    root15 = SHARDS + "_srcroot15"
    shutil.rmtree(root15, ignore_errors=True)
    spec15 = {"path": "fake/web", "name": "cfg", "label": "web15", "weight": 0.5}
    d15 = DP.local_source_dir(spec15, root15)
    os.makedirs(os.path.join(d15, "sub"))

    def put(rel, n):
        with open(os.path.join(d15, rel), "w") as f:
            for i in range(n):
                f.write(_json.dumps({"text": f"{rel} row {i}"}) + "\n")
        return os.path.getsize(os.path.join(d15, rel))

    def refused(fn, kind, *needles):
        try:
            fn()
        except kind as e:
            assert all(n in str(e) for n in needles), (needles, str(e))
            return True
        return False

    size = {rel: put(rel, n) for rel, n in (("sub/a.jsonl", 3), ("sub/b.jsonl", 2), ("sub/c.jsonl", 4))}
    whole15 = [(rel, size[rel]) for rel in sorted(size)]
    only15 = [{**spec15, "weight": 1.0}]
    read15 = lambda strict=True: [t for t, _ in MixedStream(only15, seed=0, sources_root=root15, strict=strict)]
    # files but no record: the download has not finished. A strict build refuses, a lenient read takes what is there
    assert len(DP._local_files(spec15, root15)) == 3 and len(read15(strict=False)) == 9
    assert refused(lambda: DP._local_files(spec15, root15, strict=True), FileNotFoundError, "did not finish")
    assert refused(read15, RuntimeError, "web15", "did not finish")
    # the download finishes: a two-file prefix, sized for 500 tokens of this source (hub size 0 = not known)
    record_downloads([(spec15, "rev1", [("sub/a.jsonl", size["sub/a.jsonl"]), ("sub/b.jsonl", 0)], False)], root15, 1000)
    rec15 = DP.read_fetch_record(spec15, root15)
    assert rec15["files"] == [["sub/a.jsonl", size["sub/a.jsonl"]], ["sub/b.jsonl", size["sub/b.jsonl"]]], rec15
    assert rec15["source_tokens"] == 500.0 and rec15["revision"] == "rev1" and rec15["repo"] == "fake/web"
    got15 = read15()
    assert len(got15) == 5 and not any("c.jsonl" in t for t in got15), f"only the recorded files may be read: {got15}"
    assert refused(lambda: record_downloads([(spec15, "rev1", [("sub/a.jsonl", size["sub/a.jsonl"] + 1)], False)], root15, 1000),
                   SystemExit, "on the hub"), "a file whose size differs from the hub's must stop the fetch"
    # a build that takes more of the source than was downloaded is caught before it starts
    assert DP.short_downloads([spec15], root15, 1000) == [] and DP.short_downloads([spec15], None, 4000) == []
    short15 = DP.short_downloads([spec15], root15, 4000)
    assert len(short15) == 1 and "web15" in short15[0] and "500" in short15[0] and "2e+03" in short15[0], short15
    # records only grow within a revision; a whole-source download is never short; a new revision replaces
    DP.write_fetch_record(spec15, root15, whole15[:1], revision="rev1", source_tokens=100.0)
    rec15 = DP.read_fetch_record(spec15, root15)
    assert len(rec15["files"]) == 2 and rec15["source_tokens"] == 500.0, rec15
    record_downloads([(spec15, "rev1", whole15, True)], root15, 1000)
    DP.write_fetch_record(spec15, root15, whole15[:1], revision="rev1", source_tokens=100.0)
    rec15 = DP.read_fetch_record(spec15, root15)
    assert len(rec15["files"]) == 3 and rec15["source_tokens"] is None and DP.short_downloads([spec15], root15, 1e12) == [], rec15
    DP.write_fetch_record(spec15, root15, whole15[:1], revision="rev2", source_tokens=100.0)
    rec15 = DP.read_fetch_record(spec15, root15)
    assert len(rec15["files"]) == 1 and rec15["source_tokens"] == 100.0 and rec15["revision"] == "rev2", rec15
    # a recorded file that goes missing or changes size is an error, strict or not; put back, it reads again
    DP.write_fetch_record(spec15, root15, whole15, revision="rev3", source_tokens=None)
    assert len(read15()) == 9
    os.remove(os.path.join(d15, "sub/b.jsonl"))
    for strict in (False, True):
        assert refused(lambda: DP._local_files(spec15, root15, strict=strict), FileNotFoundError, "sub/b.jsonl (missing)", "1 of the 3")
    assert refused(read15, RuntimeError, "web15", "missing or changed")
    assert put("sub/b.jsonl", 2) == size["sub/b.jsonl"] and len(read15()) == 9
    with open(os.path.join(d15, "sub/c.jsonl"), "r+") as f:
        f.truncate(10)
    assert refused(lambda: DP._local_files(spec15, root15), FileNotFoundError, "sub/c.jsonl (10 bytes", "recorded")
    # the pre-build probe applies the same rule
    from scripts.probe_sources import probe
    assert refused(lambda: probe(spec15, root15, 5), FileNotFoundError, "missing or changed")
    assert put("sub/c.jsonl", 4) == size["sub/c.jsonl"] and probe(spec15, root15, 5)["where"] == "local files (3)"
    os.remove(os.path.join(d15, DP.FETCH_RECORD))
    assert refused(lambda: probe(spec15, root15, 5), FileNotFoundError, "did not finish")
    # the download script end to end with a stand-in for the hub: plan, download, then record
    import huggingface_hub
    import scripts.fetch_sources as FS
    root15c = SHARDS + "_srcroot15c"
    shutil.rmtree(root15c, ignore_errors=True)
    hub15 = {"fake/big": [("x/0.jsonl", 40), ("x/1.jsonl", 40), ("x/2.jsonl", 40)], "fake/all": [("y/0.jsonl", 30), ("y/1.jsonl", 30)]}
    big15 = {"path": "fake/big", "label": "big15", "weight": 0.5}
    all15 = {"path": "fake/all", "label": "all15", "fetch": "all", "weight": 0.5}

    fetched15 = []

    def fake_download(repo, path, repo_type=None, revision=None, local_dir=None):
        target = os.path.join(local_dir, path)
        if os.path.exists(target):                   # like the real library: a file that is there is trusted
            return target
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write("x" * dict(hub15[repo])[path])
        fetched15.append(path)
        return target

    saved15 = (FS.remote_files, huggingface_hub.hf_hub_download, sys.argv)
    FS.remote_files = lambda spec: (hub15[spec["path"]], "revX")
    huggingface_hub.hf_hub_download = fake_download
    DP.MIXES["test15"] = [big15, all15]
    try:
        sys.argv = ["fetch_sources.py", "--mix", "test15", "--root", root15c, "--tokens", "10", "--workers", "2", "--dry-run"]
        FS.main()
        assert not os.path.exists(root15c), "a dry run must not download or record anything"
        sys.argv = sys.argv[:-1]
        FS.main()
        assert sorted(fetched15) == ["x/0.jsonl", "y/0.jsonl", "y/1.jsonl"], fetched15
        # run again after one file was cut short: only that file is fetched again, and it is whole afterwards
        with open(os.path.join(DP.local_source_dir(all15, root15c), "y/1.jsonl"), "r+") as f:
            f.truncate(7)
        assert refused(lambda: DP._local_files(all15, root15c), FileNotFoundError, "y/1.jsonl (7 bytes")
        del fetched15[:]
        FS.main()
        assert fetched15 == ["y/1.jsonl"] and len(DP._local_files(all15, root15c, strict=True)) == 2, fetched15
    finally:
        FS.remote_files, huggingface_hub.hf_hub_download, sys.argv = saved15
        del DP.MIXES["test15"]
    recb, reca = DP.read_fetch_record(big15, root15c), DP.read_fetch_record(all15, root15c)
    assert recb["files"] == [["x/0.jsonl", 40]] and recb["source_tokens"] == 5.0 and recb["revision"] == "revX", recb
    assert reca["files"] == [["y/0.jsonl", 30], ["y/1.jsonl", 30]] and reca["source_tokens"] is None, reca
    assert not os.path.exists(os.path.join(DP.local_source_dir(big15, root15c), "x/1.jsonl")), "only its share of a source is downloaded"
    # the build script runs the size check before anything else (offline: it must not get as far as the hub)
    root15b = SHARDS + "_srcroot15b"
    shutil.rmtree(root15b, ignore_errors=True)
    fwe = next(s for s in DP.PRETRAIN_MIX if DP.source_name(s) == "fineweb-edu-dedup")
    DP.write_fetch_record(fwe, root15b, [], revision="r", source_tokens=1.0e6)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r15 = subprocess.run([sys.executable, os.path.join(here, "scripts", "prepare_data.py"), "--config", os.path.join(here, "configs", "ultra.yaml"),
                          "--mix", "pretrain", "--sources-root", root15b, "--max-tokens", "1e9", "--skip-posttrain",
                          "--tokenizer-out", SHARDS + "_tok15.json", "--shards-out", SHARDS + "_out15"],
                         cwd=here, capture_output=True, text=True, timeout=300,
                         env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    text15 = r15.stdout + r15.stderr
    assert r15.returncode != 0 and "downloaded for a smaller build" in text15 and "fineweb-edu-dedup" in text15, text15[-1500:]
    assert "--tokens 1e+09" in text15 and not os.path.exists(SHARDS + "_tok15.json"), text15[-1500:]
    assert "[prepare] training" not in text15, "the build must stop at the size check, before it opens any source"
    print("  no record: strict refuses; record: exactly its files are read; lost, cut or short downloads stop the build ✓")

    print("\n[16] training may start before the build ends: the first shard is validation and the list only grows")
    from scripts.holdout_shard import holdout
    b16 = SHARDS + "_grow"
    tr16, va16 = b16 + "_train", b16 + "_val"
    for p16 in (b16, tr16, va16, va16 + "_b"):
        shutil.rmtree(p16, ignore_errors=True)
    try:
        build9(b16, CrashingStream(spec8, seed=0, crash_after=3000))
        raise AssertionError("the simulated crash did not fire")
    except RuntimeError:
        pass
    done16 = _json.load(open(os.path.join(b16, "progress.json")))["shards"]
    assert len(done16) >= 4 and not os.path.exists(os.path.join(b16, "meta.json")), len(done16)
    assert refused(lambda: holdout(b16, tr16, va16), FileNotFoundError, "has not finished")
    assert refused(lambda: holdout(b16, tr16, va16, from_progress=True), ValueError, "--val-first")
    t16, v16 = holdout(b16, tr16, va16, val_first=True, from_progress=True)
    assert [s["name"] for s in v16["shards"]] == [done16[0]["name"]], v16["shards"]
    assert [s["name"] for s in t16["shards"]] == [s["name"] for s in done16[1:]] and t16.get("partial") is True
    part16 = PackedShardDataset(tr16, 16)
    for _ in range(7):
        part16.next_batch(4)
    state16, probe16 = part16.state_dict(), part16._read(part16.pos, 200).copy()
    whole_meta16 = build9(b16, MixedStream(spec8, seed=0))             # the build resumes and finishes
    t16b, v16b = holdout(b16, tr16, va16, val_first=True)               # the same split again, on the finished build
    assert len(t16b["shards"]) > len(t16["shards"]) and t16b["shards"][:len(t16["shards"])] == t16["shards"]
    assert v16b["shards"] == v16["shards"] and not t16b.get("partial")
    assert t16b["total_tokens"] + v16b["total_tokens"] == whole_meta16["total_tokens"]
    whole16 = PackedShardDataset(tr16, 16)
    whole16.load_state_dict(state16)
    assert whole16.pos == part16.pos and np.array_equal(whole16._read(whole16.pos, 200), probe16), \
        "a run resumed on the grown training set must read the same tokens at its saved position"
    assert refused(lambda: holdout(b16, tr16, va16), ValueError, "must never change"), "switching to the last shard must be refused"
    assert refused(lambda: holdout(b16, tr16, va16 + "_b", n_val=2, val_first=True), ValueError, "saved position")
    print(f"  split at {len(done16)} finished shards, then at {len(whole_meta16['shards'])}: validation unchanged, training list only grew, same tokens at the saved position ✓")

    print("\n[17] --posttrain-only writes the chat and preference data and nothing else")
    made17 = ["/tmp/mgu_prep_tok.json", "/tmp/mgu_prep_shards", "/tmp/mgu_prep_sft.jsonl", "/tmp/mgu_prep_prefs.jsonl"]
    for path in made17:
        shutil.rmtree(path, ignore_errors=True)
        if os.path.isfile(path):
            os.remove(path)
    prep = [sys.executable, os.path.join(here, "scripts", "prepare_data.py"), "--config", os.path.join(here, "configs", "ultra.yaml"), "--smoke"]
    r17 = subprocess.run(prep + ["--posttrain-only"], cwd=here, capture_output=True, text=True, timeout=300)
    text17 = r17.stdout + r17.stderr
    assert r17.returncode == 0 and "SFT and DPO data only" in text17, text17[-1500:]
    rows17 = [sum(1 for l in open(path, encoding="utf-8") if l.strip()) for path in made17[2:]]
    assert min(rows17) >= 1, f"the chat and preference files must have rows: {rows17}"
    assert not os.path.exists(made17[0]) and not os.path.exists(made17[1]), "--posttrain-only must not train a tokenizer or write shards"
    assert "training" not in text17 and "tokenizing" not in text17, text17[-1500:]
    r17b = subprocess.run(prep + ["--posttrain-only", "--skip-posttrain"], cwd=here, capture_output=True, text=True, timeout=300)
    assert r17b.returncode != 0 and "leaves nothing to build" in (r17b.stdout + r17b.stderr), (r17b.stdout + r17b.stderr)[-800:]
    for path in made17[2:]:
        os.remove(path)
    r17c = subprocess.run(prep, cwd=here, capture_output=True, text=True, timeout=300)          # the whole pipeline still ends with step 3
    assert r17c.returncode == 0 and all(os.path.exists(path) for path in made17), (r17c.stdout + r17c.stderr)[-1500:]
    r17d = subprocess.run(prep + ["--skip-posttrain"], cwd=here, capture_output=True, text=True, timeout=300)
    assert r17d.returncode == 0 and "sft=" not in r17d.stdout, r17d.stdout[-800:]
    print(f"  chat rows {rows17[0]}, preference rows {rows17[1]}; no tokenizer, no shards; the full run still builds all four ✓")

    print("\n[18] --chat-file: the mix's chat source reads another file, and nothing else about the mix changes")
    import argparse
    import scripts.prepare_data as PREP
    c18 = SHARDS + "_chat_clean.jsonl"
    with open(c18, "w", encoding="utf-8") as f:
        for i in range(5):
            f.write(_json.dumps({"messages": [{"role": "user", "content": f"clean{i}"}, {"role": "assistant", "content": f"ok{i}"}]}) + "\n")
    before18 = _json.dumps(DP.ANNEAL_MIX, sort_keys=True)
    m18 = DP.with_chat_file(DP.ANNEAL_MIX, c18)
    assert _json.dumps(DP.ANNEAL_MIX, sort_keys=True) == before18, "the mix itself must not change"
    chat18 = [x for x in m18 if x.get("local")]
    old18 = [x for x in DP.ANNEAL_MIX if x.get("local")]
    assert len(chat18) == 1 and len(old18) == 1 and chat18[0]["local"] == c18 and old18[0]["local"] == "data/sft.jsonl"
    assert {k: v for k, v in chat18[0].items() if k != "local"} == {k: v for k, v in old18[0].items() if k != "local"}, \
        "its name, share, passes and rendering stay"
    assert [x for x in m18 if not x.get("local")] == [x for x in DP.ANNEAL_MIX if not x.get("local")], "no other source changes"
    assert [DP.source_name(x) for x in m18] == [DP.source_name(x) for x in DP.ANNEAL_MIX], "same sources in the same order"
    got18 = [t for t, _ in MixedStream(chat18, seed=0)]
    assert len(got18) == 5 * old18[0]["epochs"] and all("clean" in t and IM_START in t for t in got18), got18[:2]
    for mix, path, why in ((DP.PRETRAIN_MIX, c18, "a mix without a chat source"), (DP.ANNEAL_MIX, c18 + ".missing", "a file that is not there"),
                           (DP.ANNEAL_MIX + old18, c18, "a mix with two chat sources")):
        try:
            DP.with_chat_file(mix, path)
        except ValueError:
            continue
        raise AssertionError(f"{why} must be refused")
    notes18 = {"local": "notes.jsonl", "name": "notes", "text_field": "text", "weight": 0.0}       # a local source that is not chat
    assert [x["local"] for x in DP.with_chat_file([notes18] + DP.ANNEAL_MIX, c18) if x.get("local")] == ["notes.jsonl", c18]
    meta18 = SHARDS + "_meta18.json"
    with open(meta18, "w", encoding="utf-8") as f:
        _json.dump({"rows_by_source": {"stack-edu-code": 7, "finewiki-en": 9}}, f)
    r18 = PREP.resolve_mix(argparse.Namespace(mix="anneal", continue_from=meta18, chat_file=c18))
    assert [x["local"] for x in r18 if x.get("local")] == [c18], "the build reads the file named"
    assert {DP.source_name(x): x.get("skip") for x in r18 if x.get("after")} == {"stack-edu-code": 7, "finewiki-en": 9}, \
        "and still continues after the earlier build's rows"
    r18b = PREP.resolve_mix(argparse.Namespace(mix="anneal", continue_from=None, chat_file=None))
    assert r18b == DP.ANNEAL_MIX, "without the option the mix is the plain one"
    print("  one source repointed, four passes over the new file, bad calls refused, the build's mix carries it ✓")

    print("\n" + "=" * 72)
    print("ALL CHECKS PASSED ✅")
    print("=" * 72)


if __name__ == "__main__":
    main()
