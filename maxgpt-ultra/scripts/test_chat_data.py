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

    print("=" * 72)
    print("ALL CHAT-DATA CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()
