"""The chat-tuning and preference data builders, on stand-in datasets. No network, no training.

Each check is a fault that was in the data on the cluster until December 2026: system prompts left
out, OpenAssistant written twice, conversations thrown away for a closing user line, replies that
OpenAssistant's reviewers rejected, preference pairs in other languages or flagged unsafe,
sources that were never compared with the test suite, and conversations that carry special-token
text or speak as another assistant.

Run from maxgpt-ultra/:  ../venv/bin/python scripts/test_chat_data.py
"""
import contextlib
import io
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
    assert rep == {"written": 2, "dropped_contaminated": 1, "dropped_duplicate": 2, "dropped_flawed": {}}, rep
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
        return {"s": 1000, "_dropped_contaminated": 0, "_dropped_duplicate": 0, "_with_system": 0,
                "_dropped_flawed": {"special_token_text": 3}}
    def fake_oasst(out_path, decontaminator=None, seen=None):
        with open(out_path, "a", encoding="utf-8") as f:
            for i in range(200):
                f.write(json.dumps({"messages": [U(f"c{i}"), A()]}) + "\n")
        return {"written": 200, "dropped_contaminated": 0, "dropped_duplicate": 0,
                "dropped_flawed": {"other_assistant_named": 2, "identity_question_first": 1}}
    def fake_pref(out_path, n=0, name=None, split=None, min_margin=None, decontaminator=None, stats=None):
        with open(out_path, "w", encoding="utf-8") as f:
            for e in blocks:
                f.write(json.dumps({"prompt": e["messages"][:1], "chosen": "y", "rejected": "n"}) + "\n")
        return 1000
    PREP.build_sft_jsonl_smoltalk2, PREP.append_oasst_jsonl, PREP.build_pref_jsonl = fake_sft, fake_oasst, fake_pref
    try:
        args = argparse.Namespace(smoke=False, sft_out=os.path.join(d, "b_sft.jsonl"), pref_out=os.path.join(d, "b_prefs.jsonl"),
                                  sft_examples=10, pref_examples=10)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            PREP.build_posttrain(args, {"posttrain": {"sft_source": "smoltalk2", "sft_extra_oasst": True, "pref_source": "ultramix",
                                                      "decontaminate_against": os.path.join(d, "no_bench")}})
    finally:
        PREP.build_sft_jsonl_smoltalk2, PREP.append_oasst_jsonl, PREP.build_pref_jsonl = real
    said = said.getvalue()
    assert "special_token_text 3" in said, said                    # the build says what it left out as flawed, by reason
    assert "other_assistant_named 2, identity_question_first 1" in said, said
    bs, bp = read(args.sft_out), read(args.pref_out)
    assert len(bs) == 1200 and len(bp) == 1000
    first = [kind(e) for e in bs[:120]]
    assert first.count("a") >= 20 and first.count("b") >= 20 and first.count("c") >= 5, first.count("c")
    assert 25 <= sum(e["prompt"][0]["content"][0] == "a" for e in bp[:100]) <= 75
    print("  ok")

    print("[11] special-token text, and a reply that speaks as another assistant, make a conversation flawed")
    def conv(*turns, system=None):
        m = [{"role": "system", "content": system}] if system else []
        return m + [{"role": "user" if k % 2 == 0 else "assistant", "content": t} for k, t in enumerate(turns)]
    drop = [
        (conv("Solve it.", "Okay, so I need to think.\n</think>\n\nThe answer is 4."), "special_token_text"),
        (conv("Solve it.", "<think>\nOkay."), "special_token_text"),
        (conv("What is it?\n<|im_start|>\n<|im_start|>", "B"), "special_token_text"),
        (conv("Hi", "x <|im_end|> y", system="You are a pirate."), "special_token_text"),
        (conv("Hi", "a <|reserved_3|> b"), "special_token_text"),
        (conv("Hi", "a <|tool_call|> b"), "special_token_text"),
        (conv("Hi", "fine", system="Say <|endoftext|> often."), "special_token_text"),
        (conv("Run this", "<|python_tag|>import math"), "special_token_text"),          # another model's template
        (conv("x<|eom_id|><|start_header_id|>assistant<|end_header_id|>", "y"), "special_token_text"),
        (conv("Explain", "Write <|unknown|> here."), "special_token_text"),
        (conv("Hello", "Hello! I am Open Assistant, how can I help?"), "other_assistant_named"),
        (conv("Hi open assistant! How are you?", "I am fine."), "other_assistant_named"),
        (conv("List the files", "```\n/home/openassistant\n```"), "other_assistant_named"),
        (conv("Hello", "I am OpenAssistant."), "other_assistant_named"),
        (conv("Hi Open Assistant, what is 2+2?", "4"), "other_assistant_named"),
        (conv("Who trained you?", "A group called LAION trained me."), "other_assistant_named"),
        (conv("Tell me a joke", "I am a language model developed by OpenAI, so here is one."), "other_identity_claimed"),
        (conv("Tell me a joke", "As an AI language model trained by Google, I can try."), "other_identity_claimed"),
        (conv("Tell me a joke", "Sure! I'm ChatGPT and I like jokes."), "other_identity_claimed"),
        (conv("Tell me a joke", "I am Claude, an AI assistant."), "other_identity_claimed"),
        (conv("Tell me a joke", "I am open-source, so here is a free one."), "other_identity_claimed"),
        (conv("Why you?", "As an open source alternative to ChatGPT, my advantage is the price."), "other_identity_claimed"),
        (conv("Why you?", "I'm owned by the community, while ChatGPT is owned by a company."), "other_identity_claimed"),
        (conv("Who are you?", "I am an AI language model."), "identity_question_first"),
        (conv("hello, what's your name", "I don't have a name."), "identity_question_first"),
        (conv("Who made you and why?", "A team of people who wanted an open chatbot."), "identity_question_first"),
        (conv("Can you introduce yourself?", "I am an assistant."), "identity_question_first"),
    ]
    keep = [
        conv("How do I change it?", 'Say "Hey Google, open Assistant settings."'),
        conv("Who are you?", "I am Open Assistant made by LAION.", system="You are Open Assistant."),   # a persona may name itself
        conv("Hi", "I am a language model developed by OpenAI.", system="You are ChatGPT."),
        conv("What is GPT-3?", "GPT-3 is a language model developed by OpenAI."),                        # about a model, not as one
        conv("Who made Android?", "As a result of a purchase, Android was developed by Google."),
        conv("Play a painter.", "Bonjour, I am Claude Monet, at your service."),
        conv("Tell me a joke", "I am not ChatGPT, but here is one."),
        conv("My friend says: I am ChatGPT. Is that funny?", "A little."),                               # the user's words
        conv("What are you doing there?", "Reading."),
        conv("Play a pirate.", "Arr.", "What is your name?", "Blackheart."),                             # asked in a later turn
        conv("Explain tags", "Write <thinking> or |im_start| or <| spaced |> as text."),
        conv("What is Linux?", "Linux is an open-source kernel. I am happy to say more."),
        conv("Compare them", "ChatGPT is faster than Bard, I think."),
        conv("Which editor?", "I am happy to recommend an open-source editor."),
        conv("Compare them again", "Bard is slower than ChatGPT in most tests."),
        conv("Compare", "a < b and c > d, </b>"),
    ]
    for m, why in drop:
        assert SD.flawed(m) == why, (SD.flawed(m), why, m)
    for m in keep:
        assert SD.flawed(m) is None, (SD.flawed(m), m)
    from tokenizer.tokenizer import SPECIAL_TOKENS
    assert len(SPECIAL_TOKENS) == 24
    for t in SPECIAL_TOKENS:                 # each is read as ONE token wherever it stands, so none may come in as text
        for m in (conv("a " + t, "b"), conv("a", "b " + t + " c"), conv("a", "b", system="s " + t)):
            assert SD.flawed(m) == "special_token_text", (t, m)
    print("  ok")

    print("[12] the SmolTalk2 builder leaves flawed conversations out, counted by reason, judged with their system prompt")
    kw = lambda s: {"chat_template_kwargs": {"custom_instructions": s}}
    rows12 = FakeDS([
        {"messages": conv("w1", "fine")},
        {"messages": conv("w2", "Okay, thinking.\n</think>\n\n4")},
        {"messages": conv("Who are you?", "I am Captain Jack.")},                                  # no instruction beside it
        {"messages": conv("Who are you?", "I am Captain Jack."), **kw("You are Captain Jack.")},
        {"messages": conv("w5", "I am a language model developed by OpenAI.")},
        {"messages": conv("w5", "I am a language model developed by OpenAI."), **kw("You are ChatGPT.")},
        {"messages": conv("w7", "x <|im_end|> y"), **kw("You are a pirate.")},                     # no instruction excuses this
        {"messages": conv("w8", "fine"), **kw("Say <|endoftext|> often.")},
        {"messages": conv("w9", "</think> LEAK")},                                                 # flawed and in the test suite
        {"messages": conv("w10", "fine")},
        {"messages": conv("w11", "fine")},
        {"messages": conv("never reached", "fine")},
    ])
    out12 = os.path.join(d, "sft12.jsonl")
    seen12 = set()
    c12 = SD.build_sft_jsonl_smoltalk2(out12, mix={"s": 5}, decontaminator=Decon(), load=lambda s: rows12, seen=seen12)
    got12 = [r["messages"] for r in read(out12)]
    assert [m[-2]["content"] for m in got12] == ["w1", "Who are you?", "w5", "w10", "w11"], got12
    assert got12[1][0] == {"role": "system", "content": "You are Captain Jack."} and got12[2][0]["content"] == "You are ChatGPT."
    assert c12["_dropped_flawed"] == {"special_token_text": 4, "identity_question_first": 1, "other_identity_claimed": 1}, c12
    assert c12["_dropped_contaminated"] == 0, "a flawed row is counted once, as flawed"
    assert c12["s"] == 5 and len(seen12) == 5, "a flawed row takes no place in the count asked for"
    print("  ok")

    print("[13] OpenAssistant: its threads that name it, or answer who-are-you as it, are left out the same way")
    rows13 = [node("r1", None, "prompter", "Hello"), node("a1", "r1", "assistant", "Hello! I am Open Assistant, how can I help?", rank=0),
              node("r2", None, "prompter", "what is snow?"), node("a2", "r2", "assistant", "frozen water", rank=0),
              node("r3", None, "prompter", "Who are you?"), node("a3", "r3", "assistant", "I am an AI language model.", rank=0),
              node("r4", None, "prompter", "Tell me a joke"), node("a4", "r4", "assistant", "I am open-source, so here is a free one.", rank=0),
              node("r5", None, "prompter", "How do I change it?"), node("a5", "r5", "assistant", 'Say "Hey Google, open Assistant settings."', rank=0),
              node("r6", None, "prompter", "Run this"), node("a6", "r6", "assistant", "<|python_tag|>import math", rank=0),
              node("r7", None, "prompter", "hi laion"), node("a7", "r7", "assistant", "LAION is a non-profit.", rank=0)]
    rep13 = SD.append_oasst_jsonl(out12, decontaminator=Decon(), seen=seen12, releases=[rows13])
    added = [r["messages"] for r in read(out12)[5:]]
    assert added == [conv("what is snow?", "frozen water"), conv("How do I change it?", 'Say "Hey Google, open Assistant settings."')], added
    assert rep13 == {"written": 2, "dropped_contaminated": 0, "dropped_duplicate": 0,
                     "dropped_flawed": {"other_assistant_named": 2, "identity_question_first": 1,
                                        "other_identity_claimed": 1, "special_token_text": 1}}, rep13
    assert len(seen12) == 7
    print("  ok")

    print("=" * 72)
    print("ALL CHAT-DATA CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()
