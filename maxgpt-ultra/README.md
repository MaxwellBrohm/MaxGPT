# MaxGPT-Ultra

A 1.09B-parameter language model trained from scratch on 100 billion tokens, then tuned for
chat. Built on a modern decoder architecture (RoPE · RMSNorm · SwiGLU · GQA, plus QK-norm,
attention gates, a value residual and depth-scaled norms), with its own tokenizer and training code.

**Status, December 2026: finished.** Pretraining ran from 4 to 20 December 2026 on Intel GPUs of a
university research cluster; the chat tuning was finished on 21 December.

**Download:** the weights, the code to run them and the model cards are on Hugging Face under
Apache-2.0: [MaxGPT-Ultra](https://huggingface.co/MaxMillion404/MaxGPT-Ultra) (the chat model) and
[MaxGPT-Ultra-base](https://huggingface.co/MaxMillion404/MaxGPT-Ultra-base) (the base model).

## Results

| | language | math | code | all-around |
|---|---:|---:|---:|---:|
| Base model, 20B tokens | 52.72 | 29.00 | 9.76 | 30.49 |
| Base model, 50B tokens | 55.56 | 42.46 | 10.37 | 36.13 |
| **Base model, 100B tokens** | **58.18** | **51.44** | **12.80** | **40.81** |
| Chat model | 58.94 | 51.25 | 14.63 | 41.61 |

It can hold a short conversation and answer simple questions. It is often wrong about facts, arithmetic
and anything that takes several steps, and it loses track of long conversations. All scores, comparisons,
the five final tests and the limits: [docs/final_results.md](docs/final_results.md). How the all-around
score is defined: [docs/allround_score.md](docs/allround_score.md).

## Where to read on
- [TECHNIQUES.md](TECHNIQUES.md) - every technique, with the reason for it
- [ACES.md](ACES.md) and [docs/aces_field_notes.md](docs/aces_field_notes.md) - how the run was done on the cluster
- [PLAN.md](PLAN.md) - the original plan of June 2026 (one RTX 5070 at home); parts of it are out of date

## Layout
- `model/` - the transformer (architecture, attention, blocks)
- `tokenizer/` - 49k byte-level BPE tokenizer (train + load)
- `data/` - dataset download, filtering, tokenization to memmapped shards
- `train/` - training loop, WSD schedule, checkpoint/resume, autosave, logging
- `eval/` - perplexity + benchmark + chat vibe-test harness
- `posttrain/` - SFT and DPO
- `rag/` - retrieval + web-search tool for inference
- `gui/` - local pause/play training dashboard
- `configs/` - `ultra_h100.yaml` (the finished model's design) and `ultra_pvc.yaml` (the Intel cards it was trained on);
  `shakedown.yaml` (the prototype) and `ultra.yaml` (the first plan, for the 5070)

## The parts and their tests
- ✅ Model architecture (`model/`) - `scripts/smoke_test.py`
- ✅ Tokenizer (`tokenizer/`) - `scripts/test_tokenizer.py`
- ✅ Data pipeline (`data/`) + one-command `scripts/prepare_data.py` - `scripts/test_data.py`
- ✅ Training loop (`train/`: WSD, checkpoint/resume, divergence guard, autosave) - `scripts/test_train.py`
- ✅ Mission-control GUI (`gui/`: pause/play, live terminal + charts) - `scripts/test_gui.py`
- ✅ Eval harness (`eval/`: perplexity, MC benchmarks, sample generations) + `model/generate.py` - `scripts/test_eval.py`
- ✅ Post-training: SFT (`posttrain/sft_data.py`, `scripts/sft.py`) - `scripts/test_sft.py`; DPO (`posttrain/dpo.py`, `scripts/dpo.py`) - `scripts/test_dpo.py`; the builders of both data files - `scripts/test_chat_data.py`
- ✅ Inference: RAG retriever + attachments + web tool + grounded chat (`rag/`) - `scripts/test_rag.py`
- ✅ Chat-app tools: web search and an exact calculator, run by the app and read by the model (`rag/tools.py`, `rag/calc.py`, `rag/web.py`; switched on in `../webui/app.py`) - `scripts/test_tools.py`

DPO is built and tested, but the finished model has none: it was tried on the finished chat model and made it worse
(final test 3). A tool-call loop, where the model asks for a tool itself, is not planned: see the notes at the top of
`rag/tools.py`.

### Run the pipeline on one GPU (the 5070 box)
The finished run went through Slurm on the cluster instead: see [ACES.md](ACES.md).
```
python scripts/prepare_data.py --config configs/shakedown.yaml      # download -> 49k tokenizer -> shards
python gui/server.py --config configs/shakedown.yaml --data data/shards --out runs/shakedown
# open http://127.0.0.1:8800 and hit play; validate at 124M, then switch to configs/ultra.yaml
```

## Working across machines
This repo *is* the shared brain: `PLAN.md` (the full design) and `TECHNIQUES.md` (every
technique, with rationale) hold all the context. A Claude Code session is tied to one
machine, so the workflow is: develop on the Mac, `git push`, then run a **separate Claude
Code session on the Windows/5070 box** in the pulled repo for the GPU-heavy work. That
session reads PLAN.md + TECHNIQUES.md to pick up exactly where we are. Smoke tests run
anywhere (CPU); real training runs on the 5070.

To run the tests (from this folder, using the repo venv):
`../venv/bin/python scripts/smoke_test.py` · `scripts/test_tokenizer.py` · `scripts/test_data.py`
