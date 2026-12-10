"""The chat-tuning and preference data builders, on stand-in datasets. No network, no training.

Each check is a fault that was in the data on the cluster until December 2026: system prompts left
out, OpenAssistant written twice, conversations thrown away for a closing user line, replies that
OpenAssistant's reviewers rejected, preference pairs in other languages or flagged unsafe, and
sources that were never compared with the test suite.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_chat_data.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # maxgpt-ultra/

from posttrain import sft_data as SD
from posttrain import dpo as PD


class FakeDS(list):
    def shuffle(self, seed=0, buffer_size=0):
        return self


class Decon:
    """Stands in for the Decontaminator: any text with LEAK in it overlaps the test suite."""
    def is_contaminated(self, text):
        return "LEAK" in text

    def conversation_contaminated(self, messages):
        return any(self.is_contaminated(m.get("content") or "") for m in messages)


def U(t="hi"):
    return {"role": "user", "content": t}


def A(t="hello"):
    return {"role": "assistant", "content": t}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    d = tempfile.mkdtemp(prefix="mgu_chatdata_")

    print("[1] a closing user line nobody answered is cut off, the conversation before it is kept")
    assert SD.clean_messages([U(), A(), U("thanks")]) == [U(), A()]
    assert SD.clean_messages([U(), A(), U("a"), U("b")]) == [U(), A()]
    assert SD.clean_messages([U()]) is None and SD.clean_messages([U(), U()]) is None      # nothing left to learn from
    assert SD.clean_messages([{"role": "system", "content": "s"}, A()]) is None            # no user turn at all
    assert SD.clean_messages([U(), A(), {"role": "user", "content": " "}]) is None         # an empty turn still spoils the row
    assert SD.clean_messages([U(), A()]) == [U(), A()]
    print("  ok")

    print("[2] the system prompt kept beside the messages is written as the first message")
    rows = FakeDS([
        {"messages": [U(), A()], "chat_template_kwargs": {"custom_instructions": "  You are a pirate.  "}},
        {"messages": [U("q2"), A()], "chat_template_kwargs": {"custom_instructions": ""}},
        {"messages": [U("q3"), A()], "chat_template_kwargs": None},
        {"messages": [U("q4"), A()]},
        {"messages": [{"role": "system", "content": "Old."}, U("q5"), A()], "chat_template_kwargs": {"custom_instructions": "New."}},
        {"messages": [U("q6"), A()], "chat_template_kwargs": {"custom_instructions": "LEAK in the instruction"}},
        {"messages": [U("q7"), A(), U("bye")], "chat_template_kwargs": {"custom_instructions": "Speak French."}},
        {"messages": [U("q2"), A()]},                                           # the second row again
        {"messages": [U(), A()], "chat_template_kwargs": {"custom_instructions": "You are a pirate."}},   # the first again
        {"messages": [U(), A()], "chat_template_kwargs": {"custom_instructions": "You are a robot."}},    # other instruction: its own row
        {"messages": [U("LEAK"), A()]},
        {"messages": [U("q12"), A()]},
        {"messages": [U("never reached"), A()]},
    ])
    out = os.path.join(d, "sft.jsonl")
    seen = set()
    counts = SD.build_sft_jsonl_smoltalk2(out, mix={"s": 8}, decontaminator=Decon(), load=lambda s: rows, seen=seen)
    got = [r["messages"] for r in read(out)]
    assert got[0] == [{"role": "system", "content": "You are a pirate."}, U(), A()], got[0]
    assert got[1] == [U("q2"), A()] and got[2] == [U("q3"), A()] and got[3] == [U("q4"), A()]
    assert got[4][0] == {"role": "system", "content": "Old."} and len(got[4]) == 3, "a conversation with its own system message keeps it"
    assert got[5] == [{"role": "system", "content": "Speak French."}, U("q7"), A()], "the trimmed conversation keeps its instruction"
    assert got[6][0]["content"] == "You are a robot."
    assert got[7] == [U("q12"), A()] and len(got) == 8 and counts["s"] == 8
    assert counts["_with_system"] == 3, counts
    print("  ok")

    print("[3] what is written is compared with the test suite, the instruction included; a second copy is written once")
    assert counts["_dropped_contaminated"] == 2, counts            # q6 (in its instruction) and the LEAK question
    assert counts["_dropped_duplicate"] == 2, counts
    assert not any("LEAK" in m["content"] for c in got for m in c)
    assert not any(m["content"] == "never reached" for c in got for m in c), "it stops at the count asked for"
    assert len(seen) == 8
    key = SD.conversation_key
    assert key([U("a"), A("b")]) == key([{"role": "user", "content": "a", "id": 7}, A("b")]), "only roles and words count"
    assert key([U("a"), A("b")]) != key([U("a"), A("c")]), "a different later turn is a different conversation"
    assert key([U("a"), A("b")]) != key([{"role": "system", "content": "a"}, U("b")]), "the same words in other roles too"
    assert key([U("a"), A("b")]) != key([U("a"), A("b"), U("a"), A("b")])
    print("  ok")

    print("[4] OpenAssistant: a tree that is in both releases is written once, and the later release's copy counts")
    def node(mid, parent, role, text, **k):
        return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "lang": "en", **k}
    rel1 = [node("r1", None, "prompter", "what is rain?"), node("a1", "r1", "assistant", "water", rank=0),
            node("r2", None, "prompter", "only in the first release"), node("a2", "r2", "assistant", "kept", rank=0),
            node("r3", None, "prompter", "deleted later"), node("a3", "r3", "assistant", "gone", rank=0)]
    rel2 = [node("r1", None, "prompter", "what is rain?"), node("a1", "r1", "assistant", "water", rank=0),
            node("r3", None, "prompter", "deleted later", deleted=True), node("a3", "r3", "assistant", "gone", rank=0),
            node("r4", None, "prompter", "new in the second"), node("a4", "r4", "assistant", "fresh", rank=0)]
    merged = SD.merge_oasst_rows(rel1, rel2)
    assert len(merged) == 8 and len({r["message_id"] for r in merged}) == 8
    th = [t["messages"] for t in SD._oasst_threads(merged)]
    assert [t[0]["content"] for t in th] == ["what is rain?", "only in the first release", "new in the second"], th
    print("  ok")

    print("[5] OpenAssistant: a message its reviewers rejected is not used, and the next-best reply is")
    rows5 = [node("r", None, "prompter", "capital of France?"),
             node("bad", "r", "assistant", "Berlin", rank=0, review_result=False),
             node("good", "r", "assistant", "Paris", rank=1, review_result=True),
             node("unrated", "r", "assistant", "Lyon", rank=2, review_result=None),
             node("spam", None, "prompter", "buy my pills", review_result=False),
             node("sa", "spam", "assistant", "no", rank=0, review_result=True),
             node("r6", None, "prompter", "never reviewed", review_result=None),
             node("a6", "r6", "assistant", "still fine", rank=0, review_result=None)]
    th = [t["messages"] for t in SD._oasst_threads(rows5)]
    assert th == [[U("capital of France?"), A("Paris")], [U("never reviewed"), A("still fine")]], th
    print("  ok")

    print("[6] OpenAssistant is compared with the test suite and with what the file already holds")
    rows6 = [node("r1", None, "prompter", "what is rain?"), node("a1", "r1", "assistant", "water", rank=0),
             node("r2", None, "prompter", "a LEAK question"), node("a2", "r2", "assistant", "x", rank=0),
             node("r3", None, "prompter", "q12"), node("a3", "r3", "assistant", "hello", rank=0),     # already written in [2]
             node("r4", None, "prompter", "same words"), node("a4", "r4", "assistant", "twice", rank=0),
             node("r5", None, "prompter", "same words"), node("a5", "r5", "assistant", "twice", rank=0)]
    before = len(read(out))
    rep = SD.append_oasst_jsonl(out, decontaminator=Decon(), seen=seen, releases=[rows6[:4], rows6])
    added = [r["messages"] for r in read(out)[before:]]
    assert added == [[U("what is rain?"), A("water")], [U("same words"), A("twice")]], added
    assert rep == {"written": 2, "dropped_contaminated": 1, "dropped_duplicate": 2}, rep
    print("  ok")

    print("[7] preference pairs: English and safe only, compared with the test suite, each prompt-and-answers once")
    def pair(prompt, good="yes", bad="no", **k):
        return {"prompt": prompt, "chosen": [U(prompt), A(good)], "rejected": [U(prompt), A(bad)], **k}
    prefs = FakeDS([
        pair("p1", language="EN", llama_guard_2="safe"),
        pair("p2", language="ZH", llama_guard_2="safe"),
        pair("p3", language="EN", llama_guard_2="unsafe\nS5"),
        pair("p4"),                                                   # a source without these columns keeps its rows
        pair("p5 LEAK", language="EN", llama_guard_2="safe"),
        pair("p6", good="LEAK", language="EN", llama_guard_2="safe"),
        pair("p7", bad="LEAK", language="EN", llama_guard_2="safe"),
        pair("p1", language="EN", llama_guard_2="safe"),              # the first pair again
        pair("p9", language="en", llama_guard_2="safe"),
        pair("p10", language="EN", llama_guard_2="safe", chosen_instruct_reward=1.0, rejected_instruct_reward=2.0),
        pair("p11", language="EN", llama_guard_2="safe"),
        pair("never reached", language="EN", llama_guard_2="safe"),
    ])
    pout = os.path.join(d, "prefs.jsonl")
    stats = {}
    n = PD.build_pref_jsonl(pout, n=4, min_margin=0.0, decontaminator=Decon(), load=lambda: prefs, stats=stats)
    got7 = read(pout)
    assert [r["prompt"][0]["content"] for r in got7] == ["p1", "p4", "p9", "p11"], got7
    assert n == 4 and all(r["chosen"] == "yes" and r["rejected"] == "no" for r in got7)
    assert stats == {"written": 4, "dropped_language": 1, "dropped_unsafe": 1, "dropped_contaminated": 3,
                     "dropped_duplicate": 1, "dropped_margin": 1}, stats
    n_all = PD.build_pref_jsonl(pout, n=100, load=lambda: prefs, language=None, safe_only=False)
    assert n_all == 11, n_all                                         # with every filter off, all but the repeated pair
    print("  ok")

    print("[8] training reads the conversations mixed, not one source after the other")
    blocks = [{"messages": [U(f"a{i}"), A()]} for i in range(500)] + [{"messages": [U(f"b{i}"), A()]} for i in range(500)]
    kind = lambda ex: ex["messages"][0]["content"][0]
    mixed = SD.shuffled(blocks, 0)
    assert mixed is not blocks and [kind(e) for e in blocks[:500]] == ["a"] * 500, "the list handed over is left as it was"
    assert sorted(e["messages"][0]["content"] for e in mixed) == sorted(e["messages"][0]["content"] for e in blocks)
    for start in (0, 300, 600, 900):                                   # no stretch of 100 is all one source
        share = sum(kind(e) == "a" for e in mixed[start:start + 100])
        assert 25 <= share <= 75, (start, share)
    assert SD.shuffled(blocks, 0) == mixed and SD.shuffled(blocks, 1) != mixed, "one seed, one order"
    assert SD.shuffled(blocks, None) == blocks, "no seed: the order of the file"
    print("  ok")

    print("[9] a run keeps the order it started with: asked once, written down, read back when it resumes")
    run = os.path.join(d, "run_new")
    assert SD.data_order(run, asked=0, has_checkpoint=False) == 0
    assert read(os.path.join(run, "data_order.json"))[0]["shuffle_seed"] == 0
    assert SD.data_order(run, asked=None, has_checkpoint=True) == 0, "what the run wrote down wins over what is asked later"
    old_run = os.path.join(d, "run_old")                               # started before there was a mixed order
    os.makedirs(old_run)
    assert SD.data_order(old_run, asked=0, has_checkpoint=True) is None, "a run with checkpoints and no record read the file in order"
    assert SD.data_order(old_run, asked=0, has_checkpoint=False) is None, "and that is written down too"
    plain = os.path.join(d, "run_plain")
    assert SD.data_order(plain, asked=None, has_checkpoint=False) is None
    assert SD.data_order(plain, asked=5, has_checkpoint=False) is None
    from scripts.sft import load_examples
    with open(os.path.join(d, "blocks.jsonl"), "w", encoding="utf-8") as f:
        for e in blocks:
            f.write(json.dumps(e) + "\n")
    ex, order = load_examples(os.path.join(d, "blocks.jsonl"), os.path.join(d, "tune_a"), 0)
    assert order == 0 and ex == mixed, "the tuning script reads the mix by default"
    ex, order = load_examples(os.path.join(d, "blocks.jsonl"), os.path.join(d, "tune_b"), -1)
    assert order is None and ex == blocks, "a negative seed asks for the file's order"
    ex, order = load_examples(os.path.join(d, "blocks.jsonl"), os.path.join(d, "tune_a"), -1)
    assert order == 0 and ex == mixed, "a run that started mixed stays mixed"
    os.makedirs(os.path.join(d, "tune_c", "checkpoints"))
    open(os.path.join(d, "tune_c", "checkpoints", "latest.json"), "w").write("{}")
    ex, order = load_examples(os.path.join(d, "blocks.jsonl"), os.path.join(d, "tune_c"), 0)
    assert order is None and ex == blocks, "a run from before the change resumes in the file's order"
    ex, order = load_examples(os.path.join(d, "blocks.jsonl"), os.path.join(d, "tune_d"), 7, write=False)
    assert order == 7 and not os.path.exists(os.path.join(d, "tune_d"))
    quiet = os.path.join(d, "run_quiet")                               # the other cards' processes decide the same and write nothing
    assert SD.data_order(quiet, asked=3, has_checkpoint=False, write=False) == 3 and not os.path.exists(quiet)
    print("  ok")

    print("[10] the files the build writes are mixed too (the last stretch of pretraining reads the chat file line by line)")
    path = os.path.join(d, "ordered.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for e in blocks:
            f.write(json.dumps(e) + "\n")
    assert SD.shuffle_jsonl(path, 0) == 1000
    after = read(path)
    assert sorted(json.dumps(e) for e in after) == sorted(json.dumps(e) for e in blocks) and after != blocks
    assert 25 <= sum(kind(e) == "a" for e in after[:100]) <= 75
    assert os.listdir(d).count("ordered.jsonl") == 1 and not [n for n in os.listdir(d) if n.startswith("ordered.jsonl.")]
    import argparse
    import scripts.prepare_data as PREP
    real = (PREP.build_sft_jsonl_smoltalk2, PREP.append_oasst_jsonl, PREP.build_pref_jsonl)
    def fake_sft(out_path, mix=None, decontaminator=None, seen=None):
        with open(out_path, "w", encoding="utf-8") as f:
            for e in blocks:
                f.write(json.dumps(e) + "\n")
        return {"s": 1000, "_dropped_contaminated": 0, "_dropped_duplicate": 0, "_with_system": 0}
    def fake_oasst(out_path, decontaminator=None, seen=None):
        with open(out_path, "a", encoding="utf-8") as f:
            for i in range(200):
                f.write(json.dumps({"messages": [U(f"c{i}"), A()]}) + "\n")
        return {"written": 200, "dropped_contaminated": 0, "dropped_duplicate": 0}
    def fake_pref(out_path, n=0, name=None, split=None, min_margin=None, decontaminator=None, stats=None):
        with open(out_path, "w", encoding="utf-8") as f:
            for e in blocks:
                f.write(json.dumps({"prompt": e["messages"][:1], "chosen": "y", "rejected": "n"}) + "\n")
        return 1000
    PREP.build_sft_jsonl_smoltalk2, PREP.append_oasst_jsonl, PREP.build_pref_jsonl = fake_sft, fake_oasst, fake_pref
    try:
        args = argparse.Namespace(smoke=False, sft_out=os.path.join(d, "b_sft.jsonl"), pref_out=os.path.join(d, "b_prefs.jsonl"),
                                  sft_examples=10, pref_examples=10)
        PREP.build_posttrain(args, {"posttrain": {"sft_source": "smoltalk2", "sft_extra_oasst": True, "pref_source": "ultramix",
                                                  "decontaminate_against": os.path.join(d, "no_bench")}})
    finally:
        PREP.build_sft_jsonl_smoltalk2, PREP.append_oasst_jsonl, PREP.build_pref_jsonl = real
    bs, bp = read(args.sft_out), read(args.pref_out)
    assert len(bs) == 1200 and len(bp) == 1000
    first = [kind(e) for e in bs[:120]]
    assert first.count("a") >= 20 and first.count("b") >= 20 and first.count("c") >= 5, first.count("c")
    assert 25 <= sum(e["prompt"][0]["content"][0] == "a" for e in bp[:100]) <= 75
    print("  ok")

    print("=" * 72)
    print("ALL CHAT-DATA CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()
