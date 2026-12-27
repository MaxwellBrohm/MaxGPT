# MaxGPT-Ultra: final results

Written on 27 December 2026. The model is finished: pretraining ended on 20 December, chat tuning on 21 December, and
the last of five final tests was read on 23 December. None of the five changed the model.

The weights and the code to run them are on Hugging Face under Apache-2.0:
[MaxGPT-Ultra](https://huggingface.co/MaxMillion404/MaxGPT-Ultra) (the chat model) and
[MaxGPT-Ultra-base](https://huggingface.co/MaxMillion404/MaxGPT-Ultra-base) (the base model).

## The model

| | |
|---|---|
| Parameters | 1,093,434,943 (about 1.09 billion) |
| Shape | 22 layers, width 2,048, 16 heads (4 key/value heads), SwiGLU inner width 5,632 |
| Vocabulary and context | 49,152 entries (byte-level BPE), 2,048 tokens |
| Pretraining | 95,367 steps of 1,048,576 tokens: 100 billion tokens |
| Dates | 4 to 20 December 2026: 16 days 16 hours, queue waits included |
| Hardware | Intel Data Center GPU Max cards on a university research cluster: one card at first, then eight, then two linked nodes |
| Optimizer and rate | NorMuon, cautious weight decay 0.03; peak rate 1e-3, linear decay to zero over the last 20% of the steps |
| Held-out loss | 2.1217 at step 95,000 |
| Chat tuning | 352,072 conversations, 2 passes, 9,059 steps, supervised only (no preference tuning) |

The configuration is `configs/ultra_h100.yaml` for the model and `configs/ultra_pvc.yaml` for the Intel cards.

## How the scores are made

One test code, the same questions for every model, plain text (no chat format, no sampling). Language is the average
of five tests: LAMBADA, PIQA, Winogrande, ARC-Challenge and HellaSwag, 1,000 fixed questions each unless a row says
"every question". Math is the mean of written-out arithmetic (1,800 sums) and 300 SVAMP word problems. Code is
HumanEval, 164 problems. All-around is the plain mean of the three. The rule was fixed on 12 December, before the
100B model existed: [allround_score.md](allround_score.md).

The language part is `eval/suite.py`. The scripts of the math and code parts are not in this repository yet.

## Base model: more data kept paying

| MaxGPT-Ultra at | language | math | code | all-around |
|---|---:|---:|---:|---:|
| 20B tokens | 52.72 | 29.00 | 9.76 | 30.49 |
| 50B tokens | 55.56 | 42.46 | 10.37 | 36.13 |
| **100B tokens** | **58.18** | **51.44** | **12.80** | **40.81** |

The error of the 100B language average is 0.68 points (one standard error).

## Same size, same token budget

AI2 (the Allen Institute) published 25 models of about this size, each trained on 100B tokens of a different data
recipe (the DataDecide project). Two of them were run through the same test code.

| 100B tokens | language | math | code | all-around |
|---|---:|---:|---:|---:|
| AI2 DataDecide, DCLM-Baseline recipe | 59.32 | 10.29 | 0.0 | 23.20 |
| AI2 DataDecide, Falcon+CC (QC 10%) recipe | 59.82 | 15.27 | 0.0 | 25.03 |
| **MaxGPT-Ultra** (base model) | **58.18** | **51.44** | **12.80** | **40.81** |

On language Ultra is level with these two or slightly behind. With math and code counted it is well ahead, because its
data holds math and code and theirs is web text. Both passed 0 of 164 HumanEval problems. The stronger one was also run
with the standard HumanEval prompt and passed 0 of 164 there too.

## Known public models, language only

| model | parameters | language |
|---|---:|---:|
| SmolLM2 1.7B | 1.71B | 67.0 |
| Qwen3 1.7B base | 1.72B | 63.7 |
| Qwen2.5 1.5B | 1.54B | 63.6 |
| Llama 3.2 1B | 1.24B | 60.4 |
| Gemma 3 1B | 1.00B | 59.0 |
| **MaxGPT-Ultra** (base model) | 1.09B | **58.2** |
| GPT-2 XL | 1.56B | 51.8 |
| TinyLlama 1.1B v1.1 | 1.10B | 51.4 |
| Pythia-1B | 1.01B | 47.8 |

Ultra is 6 to 10 points above GPT-2 XL, TinyLlama and Pythia-1B (Pythia-1B has about the same size and token count). It
does not beat Gemma, Llama, Qwen or SmolLM2, and it is not the best model for its budget: in AI2's own published results
for its 25 recipes it would sit about 17th to 19th of 26, on the three tests the two test codes score the same way
(HellaSwag, PIQA and Winogrande).

## Chat model against base model

| | LAMBADA | PIQA | Winogrande | ARC-C | HellaSwag | average | error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base, 1,000 questions a test | 58.8 | 74.4 | 59.6 | 38.2 | 59.9 | 58.18 | 0.68 |
| Chat, 1,000 questions a test | 62.1 | 73.7 | 60.8 | 37.8 | 60.3 | 58.94 | 0.68 |
| Base, every question (19,472) | 56.5 | 74.4 | 59.6 | 38.1 | 60.3 | 57.79 | 0.48 |
| Chat, every question (19,472) | 61.7 | 74.0 | 60.3 | 37.5 | 61.0 | 58.91 | 0.47 |

The 1,000-question rows and the every-question rows are not comparable with each other. The gain is nearly all LAMBADA.

| | base | chat | difference | error of the difference |
|---|---:|---:|---:|---:|
| Math | 51.44 | 51.25 | -0.19 | 0.79 |
| Code | 12.80 (21 of 164) | 14.63 (24 of 164) | +1.83 | 1.83 |
| All-around | 40.81 | 41.61 | +0.80 | not worked out |

Math and code moved by no more than the error, so the chat tuning cost nothing there that these tests can see. The
all-around difference is not claimed as a gain.

## The five final tests

Each asked whether a choice already made should change. A difference of less than 2 errors counts as a tie, and a tie
keeps the choice. Where a test was read blind, the readers were AI agents, not people: each saw the replies without
knowing which model had written them.

1. **634 extra chat rows** (the model's name, greetings, two questions at once, recalling earlier turns): **kept.** The
   same tuning with and without them, 505 replies each, 16 blind readers. On the 38 prompts that decide it, the share of
   wrong replies was 0.042 lower with them in one reading (error 0.035) and 0.032 lower in the other (0.033), so the
   model is not worse with them.
2. **The last snapshot, or an average of the last ones: the last snapshot.** Its held-out loss in this test was 2.073242.
   Averages of the last 1,000, 2,000 and 4,000 steps were worse by 0.000122, 0.000133 and 0.000458. (This reading covers
   more of the held-out set than the 2.1217 in the first table, so the two are not comparable.)
3. **Preference tuning (DPO) after the chat tuning: not applied.** The language average on every question fell from 58.88
   to 45.90, 47.28 and 50.30 at strengths 0.1, 0.3 and 0.5, and the replies were broken. This says that this recipe
   failed, not that preference tuning cannot help. The code is `posttrain/dpo.py`. (58.88 is the chat model scored in the
   same job as the tuned ones. The 58.91 above is a job of its own; a few answers differ from job to job.)
4. **One pass over twice as many chats, or two passes: a tie, two passes stay.** 450 prompts read blind, twice: one pass
   better 110, two passes better 130, no difference 210; then 120, 135 and 195. One limit: 99.8% of the added chats had
   already been read once in pretraining.
5. **40% or 20% special text in the last stretch of pretraining: a tie, 40% stays.** Two short side runs scored 38.25
   and 37.75 all-around, a difference of 0.49 with an error of 0.44. These are test runs, not the finished model.

## Chat settings

Temperature 0.3, top-k 50, at most 400 new tokens, and a repetition penalty of 1.2 that counts only the last 64 tokens of
the reply being written, never the prompt. The limit is 400 because of 186 test replies 18 were unfinished at 200 tokens
and 2 at 400. Every conversation starts with one system line, `ULTRA_SYSTEM_50B` in `../webui/app.py`.

With web search or the calculator switched on, the app looks things up or calculates and hands the model the result. The
model does not call tools by itself. Both are off by default.

| questions | alone | with the result handed over |
|---|---:|---:|
| Common facts | 12 of 12 | 12 of 12 |
| Harder facts | 19 of 20 | 20 of 20 |
| Things from 2024 to 2026 | 1 of 10 | 6 of 10 |
| Sums (8 sums, 2 replies each) | 9 of 16 | 16 of 16 |

Pasted search results also derail small talk: 4 of 8 such messages went wrong.

## Limits

- **Long conversations.** On a sample of a 12-turn memory test (91 conversations, 1,048 replies, one seed) it passed 18 of
  186 checks and scored 2.4 of 100 (interval 0.0 to 7.1), where the test's bar is 40. In 29 of the 91 conversations the
  earliest turns fell out of the 2,048-token window, but only 20 of the 186 checks asked about a turn that was gone, so
  the window is not the main reason.
- **Repeating itself.** In that sample 203 of 957 later replies (21%) were word for word a reply it had already given in
  the same conversation.
- **Plain statements.** A first message that is neither a question nor an instruction often gets a refusal: 18 of 80 in
  one check, against 1 of 40 questions and instructions. "I'm thinking about learning to paint with watercolors." got
  "I'm sorry, but I can't assist with that."
- **Everyday mistakes.** Sums with time, simple logic, trick questions, two-part questions and step-by-step instructions
  often go wrong. Asked when a movie ends that starts at 7:30 PM and lasts 2 hours, it said 10:30 PM.
- **Facts.** It states wrong facts in fluent text, and it knows nothing after its training data.
- **Safety.** It has had no safety tuning beyond what its chat data carries. Do not rely on it for facts, numbers, advice
  or decisions.
- **One run, one seed.** Smaller gaps between scores than the errors above are noise. The model was trained on English only.

## Training data

Pretraining read one fixed mix, built once before the run (shares as the build reported them):

| source | dataset on Hugging Face | share |
|---|---|---:|
| FineWeb-Edu (deduplicated) | `HuggingFaceTB/smollm-corpus` | 24% |
| DCLM-Baseline | `mlfoundations/dclm-baseline-1.0-parquet` | 20% |
| Nemotron-CC-v2, High-Quality | `nvidia/Nemotron-CC-v2` | 14% |
| Stack-Edu code (quality score 3 and up) | `common-pile/stackv2_edu_filtered` | 12% |
| Nemotron-CC-v2, Diverse-QA | `nvidia/Nemotron-CC-v2` | 8% |
| Nemotron-CC-v2, High-Quality-Synthetic | `nvidia/Nemotron-CC-v2` | 6% |
| FineWiki (English) | `HuggingFaceFW/finewiki` | 5% |
| FineMath 3+ | `HuggingFaceTB/finemath` | 4% |
| InfiWebMath 3+ | `HuggingFaceTB/finemath` | 4% |
| Cosmopedia v2 | `HuggingFaceTB/smollm-corpus` | 3% |

For the last 20% of the steps, 40% of every step came from a second mix the model had not seen (about 7.8 billion
tokens, worked out from the schedule): Stack-Edu code 38.2%, FineMath 4+ 35.6%, FineWiki pages the main mix did not use 14.1%, SmolTalk2 conversations
as plain chat text 11.6%, InfiWebMath 4+ 0.5%. This mix was rebuilt on 16 December. `ANNEAL_MIX` in `data/prepare.py`
is the earlier version of it and has other shares.

The chat tuning used conversations from SmolTalk2 and from OpenAssistant (oasst1 and oasst2), plus 1,434 written for this
model. Dropped before tuning: reasoning traces, special-token text inside messages, conversations where the assistant
names another model or maker as itself, exact duplicates, and anything that shares a 13-word run with the test questions.

No training data is in this repository. Each dataset keeps its own license and terms; Nemotron-CC-v2 is a gated dataset
under NVIDIA's data agreement for model training. The FineWeb-Edu part was read in crawl-date order and the run ended
inside its 2016 crawls, so educational web pages from that source stop there.
