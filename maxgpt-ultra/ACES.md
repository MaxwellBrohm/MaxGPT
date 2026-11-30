# MaxGPT-Ultra on the class allocation (TAMU ACES)

The plan of 30 Nov 2026: start the real 100B-token run on the class's H100 allocation, pause it at
20B tokens, and show a chat-tuned copy of that checkpoint the week of 7 Dec. After the presentation
the same run continues from the untouched checkpoint.

**Status: written before any job has run. Nothing here has been executed on ACES.** Cluster facts
were read from the HPRC and ACCESS pages on 29 Nov 2026. Speeds are estimates until the launch test.
The code is tested on CPU (see "Tests" in `NAIRR.md`, plus the tests named below).

## 1. What the budget buys

| Fact | Value | Source |
|---|---|---|
| ACCESS credits to ACES service units | 1 credit = 8 SU, so 200,000 credits = 1,600,000 SU | ACCESS exchange calculator (rate 0.125) |
| Charge per hour | 1 SU per core + 128 SU per H100; memory counts as cores (488 GB = 96 cores) | HPRC "AMS" page |
| A 4x H100 job with 32 cores and 160 GB | 544 SU per hour (136 per GPU-hour) | from the two rows above |
| On ACES today | 50,000 SU (6,250 credits, 3.1% of the class budget) | allocation page, to confirm with `myproject -m` |

| Share of the class budget | Credits | SU | H100-hours | Tokens at 47,500 per second per GPU |
|---|---|---|---|---|
| What is on ACES now | 6,250 | 50,000 | 368 | about 63B |
| 30% | 60,000 | 480,000 | 3,529 | about 600B |
| 50% | 100,000 | 800,000 | 5,882 | about 1,000B |

| Step | SU (estimate) |
|---|---|
| Data build, one CPU node for 14 to 20 hours | 1,350 to 1,900 |
| Launch test, 2 H100s for an hour | about 270 |
| Proxy A/B, 10 single-GPU runs of about 3 hours | about 4,200 |
| Main run to 20B tokens (23 to 37 hours on 4 H100s) | 12,500 to 20,100 |
| Demo: decay branch of 5B tokens, three fine-tuning runs, scoring | 7,500 to 9,000 |
| **Everything up to the presentation** | **about 26,000 to 36,000 (under 2.5% of the class budget)** |
| Later: 20B to 100B tokens | 50,000 to 80,000 more |

The whole 100B run is about 6 to 7% of the class budget. The 50,000 SU on ACES today cover the
presentation. Continuing to 100B needs the PI to exchange about 6,000 to 10,000 more credits to ACES.

## 2. Why the demo model is a branch

Until 80% of its tokens the run trains at its peak learning rate, so the raw 20B checkpoint is a
model that has not been annealed. The model to show is made from a copy, two ways, and the better
one by test is used:

- **Route A, minutes:** average the last weights-only snapshots (`scripts/merge_weights.py`), then
  chat fine-tune. Published results: a uniform mean over a window acts like a linear decay over it,
  and a merged base is as good or better after fine-tuning (arXiv 2507.17634, 2505.12082).
- **Route B, about 8 hours:** `scripts/branch_run.py` copies the checkpoint into its own run, which
  decays to zero over 5B more tokens with the decay-phase data blend, then chat fine-tune. A real
  decay reaches a lower loss than a merge (about 0.07 nats at 1B in arXiv 2603.16127).

`branch_run.py` records the checkpoint's SHA-256, marks it read-only and never writes to the run it
reads. Running it again later proves the file is still byte-identical.

## 3. Access (Max; no credits)

1. Sign in at https://portal-aces.hprc.tamu.edu with the ACCESS account. Utilities, then **sshca**.
   Download `id_aces_tamu` and `id_aces_tamu-cert.pub` into `~/.ssh/` and `chmod 600` both.
   The certificate lasts 49 hours: repeat this download when it expires.
2. Add to `~/.ssh/config` (replace USERNAME with the ACES username):

```
Host aces-jump.hprc.tamu.edu
    User USERNAME
    IdentityFile ~/.ssh/id_aces_tamu
    Port 8822
Host login.aces.hprc.tamu.edu
    ProxyJump aces-jump.hprc.tamu.edu
    User USERNAME
    IdentityFile ~/.ssh/id_aces_tamu
```

3. `ssh login.aces.hprc.tamu.edu`. On ACES, put the Hugging Face token in `~/.bashrc` yourself:
   `export HF_TOKEN=...` (the account that was approved for the NVIDIA dataset).

ACES is reachable from the United States only. Login nodes allow 8 cores and one hour of CPU time
per process, which is enough for everything in section 4.

## 4. Free setup on the login node (no credits)

```bash
myproject -m                         # the account number for -A, and the SU balance
gpuavail                             # which nodes have idle H100s, and how many per node
cd /scratch/group/<project> && mkdir -p $USER && chmod 700 $USER && cd $USER
git clone https://github.com/MaxwellBrohm/MaxGPT.git && cd MaxGPT/maxgpt-ultra && mkdir -p logs
module spider Python                 # pick a 3.10+ module, then:
module load <that module> && python -m venv $SCRATCH/maxgpt-venv && source $SCRATCH/maxgpt-venv/bin/activate
pip install torch && pip install -r requirements.txt
cp slurm/aces/env.example.sh slurm/env.sh      # then edit its two EDIT lines
python scripts/smoke_test.py && python scripts/test_restart.py && bash scripts/test_slurm_chain.sh
python scripts/probe_sources.py --mix pretrain-nemotron --rows 10     # the NVIDIA text field, at last
python scripts/fetch_sources.py --mix pretrain-nemotron --root data/sources --tokens 1.0e11 --dry-run
maxconfig -f slurm/aces/pretrain.sbatch        # what the scheduler would charge
```

The repository goes in the allocation's 5 TB project space, private (`chmod 700`): the NVIDIA data
may not be readable by anyone else. Never put the virtual environment or caches in `$HOME` (10 GB).

## 5. Steps that spend credits (each waits for a go)

All from `maxgpt-ultra/`, with `A=<account from myproject -m>`.

**5.1 Data.** `sbatch -A $A slurm/aces/data.sbatch` downloads about 500 GB through the proxy, trains
the tokenizer, builds the proxy shards and then the 100B shards. Commit the tokenizer file.
Training may start before it ends. Once `data/shards/progress.json` lists 230 or more shards:

```bash
python scripts/holdout_shard.py --shards data/shards --train data/shards_train --val data/shards_val_ultra --val-first --from-progress
```

The first shard is the validation set for the whole run. Run the same line again when the build has
finished; it only adds shards to the end of the training list and refuses anything else.

**5.2 Launch test, 2 H100s for an hour** (as soon as the proxy shards exist):

```bash
MAXGPT_GPUS=2 MAXGPT_RUN=runs/launch_test MAXGPT_TRAIN_SHARDS=data/shards_proxy_train MAXGPT_VAL_SHARDS=data/shards_proxy_val \
MAXGPT_EVAL_EVERY=50 sbatch -A $A -p gpu_debug --gres=gpu:h100:2 --cpus-per-task=16 --mem=80G -t 01:00:00 -J maxgpt-launchtest slurm/aces/pretrain.sbatch
```

Check as in `NAIRR.md` 6a: two GPUs in the `[train]` line, tokens per second (double it for four
cards), an evaluation and a benchmark score at step 50, the clean stop 45 minutes in, a checkpoint.

**5.3 Proxy A/B.** `sbatch -A $A slurm/aces/proxy.sbatch` (ten runs), plus `--array=10` for the
plain-mix data arm. Then `python scripts/proxy_verdict.py --runs runs/proxy`. The rule is fixed in
that script. What each verdict changes in `configs/ultra_h100.yaml`:

| Arm adopted | Change |
|---|---|
| `lr_1e-3` | `lr: 8.0e-4`, `weight_decay: 0.04` (the product stays at about 3e-5) |
| `lr_2e-3` and it beats `lr_1e-3` | `lr: 1.0e-3`, `weight_decay: 0.03`; never 2e-3, which is the edge of divergence in the 1B sweeps |
| `lr_4.5e-4` only | `lr: 4.0e-4` |
| `lr_2e-4` | `lr: 2.5e-4` |
| `peri_ln`, `peri_ln_noscale`, `relu2` | as in `NAIRR.md` |
| `plainmix` | the plain web mix is clearly better: rebuild the long shards with `MAXGPT_MIX=pretrain` |
| nothing | keep the file as it is |

If the A/B is not finished by the cutoff in section 6, launch the config as committed.

**5.4 The main run, paused at 20B tokens:**

```bash
for i in 1 2; do MAXGPT_PAUSE_AT_STEP=19072 sbatch -A $A slurm/aces/pretrain.sbatch; done
bash slurm/status.sh
```

Step 19,072 is 20.0B tokens and is also a permanent milestone (`milestone_00019072.pt`). The run
writes a weights-only snapshot every 250 steps and keeps the last 20. When it stops it leaves
`PAUSED`, and queued links exit on their own.

**5.5 The demo model.** Route A:

```bash
python scripts/merge_weights.py --run runs/pretrain --upto 19072 --window-steps 1000,2000,4000 --out-dir runs/demo_merge
MAXGPT_SFT_INIT=runs/demo_merge/merged_00002000.pt MAXGPT_SFT_OUT=runs/sft_merge MAXGPT_SFT_LR=2e-4 MAXGPT_SFT_WARMUP=0 \
MAXGPT_SFT_DECAY=0.5 MAXGPT_SFT_SHAPE=linear sbatch -A $A -J sft-merge slurm/aces/sft.sbatch
```

Score the three merges on the validation shard first and fine-tune the best:
`python scripts/eval_loss.py --config configs/ultra_h100.yaml --data data/shards_val_ultra runs/demo_merge/merged_*.pt runs/pretrain/checkpoints/milestone_00019072.pt`.
Route B:

```bash
python scripts/branch_run.py --from runs/pretrain/checkpoints/milestone_00019072.pt --to runs/demo25 --config configs/ultra_h100_demo25.yaml
MAXGPT_RUN=runs/demo25 MAXGPT_CONFIG=configs/ultra_h100_demo25.yaml sbatch -A $A -J maxgpt-demo slurm/aces/pretrain.sbatch
# when runs/demo25/DONE exists:
MAXGPT_SFT_INIT=runs/demo25/checkpoints/<last ckpt>.pt MAXGPT_SFT_OUT=runs/sft_decay MAXGPT_SFT_LR=1e-4 \
MAXGPT_SFT_DECAY=0.5 MAXGPT_SFT_SHAPE=linear sbatch -A $A -J sft-decay slurm/aces/sft.sbatch
```

To save 7 hours, branch at 15B instead (`milestone_00014304.pt` with `configs/ultra_h100_demo20.yaml`):
it runs beside the main run and gives a true 20B-token model. Fine-tuning values: a base from the
constant-rate stretch wants a rate near the pretraining peak and a long decay; a decayed base wants
about a third of the peak (arXiv 2603.16127, 2502.02737). Two epochs. These are starting points.

**5.6 Pick, and bring it home.** Score each candidate with `scripts/eval_suite.py`, read the same
ten prompts on each, keep the better. Export weights only (4.4 GB) and copy it to the Mac:

```bash
python -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); torch.save({'model':c['model'],'step':c['step']}, sys.argv[2])" runs/sft_merge/checkpoints/<last>.pt ultra-20b-chat.pt
```

**5.7 After the presentation.** `python scripts/branch_run.py --from runs/pretrain/checkpoints/milestone_00019072.pt --to x --config configs/ultra_h100_demo25.yaml --verify-only`
proves the checkpoint is unchanged. Delete `runs/pretrain/PAUSED` and submit links without
`MAXGPT_PAUSE_AT_STEP`.

## 6. Dates

Assuming 150,000 to 240,000 tokens per second on 4 H100s (a published 1B model of the same width runs at
about 55,000 per H100) and no queue wait, both unmeasured here:

| When | What |
|---|---|
| Mon 30 Nov | Access and free setup. Go for the data job by evening. |
| Tue 1 Dec | Launch test in the morning, proxy A/B through the day. A/B cutoff: Wed 2 Dec, noon. |
| Tue night to Wed 2 Dec, noon | The main run starts. |
| Thu 3 Dec | 20B tokens reached 23 to 37 hours after the start. Routes A and B begin. |
| Fri 4 Dec | Fine-tuned candidates scored, one picked, copied to the Mac. |
| Sat 5 and Sun 6 Dec | Rehearsal and slack. |

**Latest start of the main run that still reaches 20B with a day of slack: Thu 3 Dec, evening.**
Later than that, show the newest 5B milestone that exists by Sat 5 Dec noon (each 5B takes 6 to 9
hours); routes A and B work from any milestone, with the matching branch config.

## 7. Unknown until login

Whether a 4x H100 node is free and how long the queue is (`gpuavail`); the real speed; whether the
proxy carries 500 GB from Hugging Face at a usable rate (if not, set `HF_HUB_DISABLE_XET=1` or ask
the help desk); which Python module exists; whether ACCESS service units expire with the Texas A&M
fiscal year; how long a 4.4 GB copy through the jump host takes (the documented route for large
files is the Globus collection "ACCESS TAMU ACES DTN").
