# MaxGPT-Ultra on the class allocation (TAMU ACES)

The plan of 30 Nov 2026: start the real 100B-token run on the class's H100 allocation and show a
chat-tuned copy of an early checkpoint (20B tokens if the queue allows) at the presentation, which
is on Mon 14 Dec. The run itself goes on to 100B; 20B, 50B and 100B are the points that get
compared.

**Status, 20 Dec 2026: the run is finished**, all 95,367 steps (100B tokens). Results: `docs/final_results.md`.
The rest of this file is the plan and the record as they were written during the run.

**Status, 4 Dec 2026, 01:15 CST: the run is training.** It started at 00:21 CST on one Intel
GPU and moved to eight Intel GPUs at 01:06 (63,900 tokens per second, about 5.2B tokens a day).
The H100s never gave it a slot: from 1 Dec 16:25 CST on, no H100 job of ours started (section 2a
has the reasons). On 3 Dec the trainer was ported to the cluster's other GPUs, the Intel Data
Center GPU Max 1100 cards of the `pvc` partition (section 2d), where a job starts within minutes.
The H100 links stay queued; the run goes to whichever job can train it best (5.4).
**6 Dec: a link of the run can span two nodes of linked cards, and that is a third faster.**
Tried through the job chain on a test run (4 + 4 cards on ac081 and ac085): 87,400 tokens per
second against 65,500 for the eight cards without a link that the run is on, the same loss as
the run's own first 120 steps to four decimals, and a hand-over, a stop at the time limit, a
restart, evaluations, the benchmark suite, snapshots and a milestone all passed
(`docs/aces_field_notes.md`, section 11). The long run itself has not been moved: that takes a
link queued for it with `bash slurm/aces/queue_run.sh --no-pause --pvc -A <account> 8n2` (5.4).
The link of 6 Dec 00:52 CST was the first to send the gradient as one piece in the real run:
its check on eight cards came back right in 12.0 s and it trains at about 65,500.
A side run or a test on the same account is queued with `MAXGPT_NAME=<name>` and its own
`MAXGPT_RUN`, so that its links and the long run's never take each other for their own kind.
**4 Dec, afternoon.** Measured where a step's time goes on eight Intel cards: the exchange of the
gradient takes 4.6 of 16.4 seconds, because the cards have no link to each other and everything
goes through host memory (`docs/aces_field_notes.md`, section 11). One DDP bucket for the whole
gradient is 6.6% faster. It was put into `configs/ultra_pvc.yaml`, taken out again the same
afternoon before any link used it (the two-node test of 4 Dec got a wrong value from a piece
that size), and put back once the exchange of one 4.2 GB piece was proven exact on one node.
A test with a oneCCL setting that lets the cards read each other's memory cost node ac024 one of
its cards: reported to the help desk, the setting is not to be used, new links keep off ac024, and
the card check now fails a node that shows fewer cards than the job was given.
**4 Dec, 14:10 CST: the data is complete and the stop at 35B is gone.** The build finished
(100.0B tokens of pretraining shards, 99.9B of them in the training list, and the 8.0B
decay-phase tokens in `data/shards_anneal`; 5.1). Every shard file has the size its list says,
and `runs/pretrain/PAUSE_AT` holds `none`: a link that starts from now on trains to the end of
the run, which reads 92.2B tokens of the one stream and 7.8B of the other. The nodes no link may
be given are set in the cluster's `slurm/env.sh` from now on (5.4): two links that queued
themselves again that afternoon had lost ac024 from their lists.
**4 Dec, 15:30 CST.** The exchange of the gradient is now proven exact, value for value, on an
eight-card and on a four-card node, in one piece and in 25 MB pieces (`scripts/exchange_check.py`;
field notes, section 11), and at 15:30 on a two-card node as well: the one-piece setting is back
in `configs/ultra_pvc.yaml` (6.6% faster on eight cards; a link uses it from its next start; it
is not for a group that spans nodes). A second eight-card node, ac068, has a card that cannot be reached (not from our jobs): it
is on the list in `slurm/env.sh` with ac024 and ac089, which leaves ac028 and ac032 for an
eight-card link. Two whole four-card nodes as one group of eight are being measured (their cards
exchange a gradient about fifty times faster than an eight-card node's).
**4 Dec, evening.** The Intel nodes are of three kinds: cards linked to each other, cards without
a link, and older nodes that do not say. Slurm names the kind in each node's features, and the
count of cards does not tell it (field notes, section 11). The proof of 15:30 covered a linked
four-card node, a linked two-card node and an eight-card node without a link. The second two-node
test was given one node of each kind, and its process group died while forming: nothing was
measured, and the test is queued again on two nodes of one kind. Because a link of the run can
land on a kind nobody has tested, the trainer now proves the exchange on its own cards at every
start before it sends the gradient as one piece: a test buffer of the gradient's size, every
value compared on every card. If a value is wrong it trains with 25 MB pieces, as the run did
until now, and leaves a file `EXCHANGE_WRONG` in the run folder; a group that spans nodes is
refused the setting (`settle_bucket_setting` in `train/dist.py`).
**4 Dec, 21:00 CST.** That check ran on real cards for the first time (four cards without a
link, the repository as committed): the exchange of one piece was right in every value, the
check took 10.0 seconds, and the job trained at about 37,700 tokens per second with one piece
and 35,800 with 25 MB pieces, against 45,200 on four linked cards. The run's repository on the
cluster was brought to that commit at 20:55 CST, so the link that starts on 6 Dec at 01:01 CST
is the first to use one piece in the real run and the first to run the check on eight cards.
The three nodes with a card that cannot be used (ac024, ac068, ac089) were checked again and
reported to the site's help desk.
Before that: access works, the sources are downloaded (476 GB), the tokenizer, the proxy shards
and the chat data are built, and the first 35.3B tokens of the long run's shards exist (353
shards; the build was stopped there on purpose, see 5.1). Four of the eleven proxy runs finished
on 1 Dec and set the learning rate (5.3).
The code is tested on CPU (see "Tests" in `NAIRR.md`, plus the tests named below).

## 1. What the budget buys

| Fact | Value | Source |
|---|---|---|
| ACCESS credits to ACES service units | 1 credit = 8 SU, so 200,000 credits = 1,600,000 SU | ACCESS exchange calculator (rate 0.125) |
| Charge per hour | 1 SU per core + 128 SU per H100; memory counts as cores (488 GB = 96 cores) | HPRC "AMS" page |
| A 4x H100 job with 32 cores and 160 GB | 544 SU per hour (136 per GPU-hour) | from the two rows above |
| On ACES | 850,000 SU since 3 Dec (50,000 at first, then 100,000 more credits exchanged on 2 Dec); 5,189 used by 3 Dec | `myproject -m` |

| Share of the class budget | Credits | SU | H100-hours | Tokens at the measured 42,000 per second per GPU |
|---|---|---|---|---|
| On ACES at first (30 Nov) | 6,250 | 50,000 | 368 | about 56B |
| On ACES since 3 Dec | 106,250 | 850,000 | 6,250 | about 945B |
| 30% | 60,000 | 480,000 | 3,529 | about 530B |
| 50% | 100,000 | 800,000 | 5,882 | about 890B |

| Step | SU (spent, or estimated from the measured speed) |
|---|---|
| Data: the stuck first job, then 35.3B tokens of shards, then the chat data | 1,223 (spent) |
| One-card speed test | about 90 (spent) |
| Launch test, 4 H100s for an hour | about 540 |
| Proxy A/B, 11 single-GPU runs of about 6 hours | about 8,900 |
| Main run to 20B tokens: 132 card-hours on any job size (136 to 141 SU each) | about 18,200 |
| Demo: merged weights, two or three fine-tuning runs, scoring (no decay branch) | about 1,500 |
| **Everything up to the presentation** | **about 30,500 (under 2% of the class budget)** |
| A decay branch of 5B tokens for the demo, if wanted | about 4,400 more |
| Later: the rest of the data, and 20B to 100B tokens | about 72,000 more |

The whole 100B run is about 89,000 SU, 5.5% of the class budget, and since the exchange of 2 Dec
the units for it are on ACES. Units are no longer what limits the run; the queue is.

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

## 2a. The queue (measured 1 Dec 2026)

ACES has about 20 usable H100s for every project (30 on paper; two nodes were drained). From the
cluster's own records (`sacct -a -r gpu`), jobs that started between 21 Nov and 1 Dec:

| Job size | Started | Median wait | Slowest quarter |
|---|---|---|---|
| 1 H100 | 3,528 | 5.3 hours (a third under 1 hour) | 19 hours or more |
| 2 H100s | 206 | 7.6 hours (12 for jobs that ran 4 hours or more) | 25 hours or more |
| 4 H100s, limit of 2 hours or less | 2 | 1.2 and 2.5 hours | |
| 4 H100s, long | 1 | 64 hours | |

Through all of November, four-card jobs with a limit of 16 hours or more waited from 14 hours to
12 days, about 2 days typically. The scheduler plans only one day ahead (`bf_window` is the
default) while jobs may run two, so a long multi-card job gets a reserved start only when it is at
the top of the queue; otherwise one-card jobs keep taking each card as it frees.

**Priority is fair share, and fair share counts CPU-hours only.** Priority here is almost all
"fair share" (500,000 times a 0-to-1 factor ranked over every account's recent use, half-life 14
days). Slurm bills cores, not GPUs (`billing=` equals the core count). Our factor fell from 1.0 to
0.24 over the 12.5 hours the 96-core data build ran, which moved us from the front to 17th of 162
eligible jobs; the estimate from `sshare` is 0.15 at 1.5 times that use (about 115th). So:

- CPU work is rationed. The data build was stopped once it had what the presentation needs.
- GPU jobs ask for 2 cores per card at most (one process per card, data read from memory-mapped
  shards); since 3 Dec the one-card links ask for 1 (`MAXGPT_CORES_PER_GPU=1` in `slurm/env.sh`),
  which is being measured.
- The run takes whatever job size starts first (5.4). The trainer gives the same steps on 1, 2
  or 4 cards and a run may change between jobs (`scripts/test_ddp.py` [6b]).

Check the current state with:
`squeue -p gpu -t PD -h -o "%Q %u %b %l %r" | sort -rn | head -30`, `sprio -j <job>`, `sshare -U -l`.

**What starts at our priority (measured 3 Dec).** From 1 Dec 16:30 to 3 Dec 21:00 CST none of our
jobs started (limits of 8, 24 and 48 hours; about 120 eligible jobs ahead, fair share unchanged at
0.242). In the same 52 hours 714 H100 jobs did start, 143 of them from accounts at or below our
priority, and every one of those had a limit of two hours or less: 105 with 20 minutes or less
(median wait 2.8 hours), 35 with 55 minutes (median wait 13.7 hours), 2 a little longer. The
scheduler fits a short job into a gap in front of a job that is still waiting for its cards. On
the quieter days before (28 to 30 Nov) low-priority jobs of one and two days started too. So a
long run on this cluster has to be able to live on one-hour jobs, and to move up to a longer or
bigger job when one starts. That is what 5.4 now does. `docs/aces_field_notes.md` section 5 has
the tables.

**Why our priority is where it is, and when it changes (measured 3 Dec).** Every account has the
same share, so fair share is the account's decayed core-hours ranked against the other 895
accounts, counted in users. One account with 541 users sits at about 865 core-hours. Ours is at
1,116 (the data build), just on the wrong side: 0.24 instead of about 0.42, which is the
difference between nothing over an hour starting and jobs of 4 to 8 hours starting after about 5
hours. Use decays by 4.8% a day, so the account gets under 865 about 5 days after it stops
using cores (about 8 or 9 Dec), and each core-hour used before then adds about half an hour.
So until then: one core per card, no data build, and the side experiments wait. After that the
same budget holds: about 42 core-hours a day keep an account at that level, which is one card
around the clock with 1 core, and not with 2.

## 2b. Speed (measured 1 Dec 2026)

One H100 PCIe (81.6 GB, driver 580.196.07, PyTorch 2.15.0 built for CUDA 13.2), the real model
and config, `micro_batch: 8`:

| | Tokens per second | Peak GPU memory |
|---|---|---|
| 4 cores | 42,000 | 48.3 GB |
| 2 cores | 41,900 | 47.8 GB |
| 2 cores, `micro_batch: 16` | does not fit (out of memory at 79 GB) | |

So one card does about 3.6B tokens a day, and 20B tokens is 132 card-hours: 5.5 days on one
card, 2.8 on two, 1.4 on four if four cards scale (not yet measured here). Two cores per card
cost nothing. The proxy model (176M) runs at about 152,000 tokens per second, 5.5 hours for its 3B.

The first step of a job took 15 minutes for the real model and 23 for the proxy: `torch.compile`
tuning its kernels, into a cache in the job's own `/tmp`. A second run in the same job started in
34 seconds. `slurm/env.sh` now points `TORCHINDUCTOR_CACHE_DIR` at one folder on scratch, so later
jobs should skip most of that; whether they do is not yet confirmed.

## 2d. The Intel GPUs (measured 3 and 4 Dec 2026)

The `pvc` partition has about a hundred Intel Data Center GPU Max 1100 cards (48 GB). The same
model and data at `micro_batch: 4` with twice the accumulation (`configs/ultra_pvc.yaml`: the
same tokens and the same data windows per step), through the trainer:

| Cards | Cores | Tokens per second | Tokens a day | 20B tokens take |
|---|---|---|---|---|
| 1 | 1 | 12,900 | 1.1B | 18 days |
| 2 | 2 | 23,350 | 2.0B | 9.9 days |
| 4 | 4 | 45,200 | 3.9B | 5.1 days |
| 8 | 16 | 64,000 to 67,000 | 5.5B | 3.6 days |

Eight Intel cards are worth about one and a half H100s and started within a minute to an hour
on the night they were tried. One, two or four cards cost what an H100 costs per token (about
900 SU per billion); eight cost about 40% more (1,290), because each gives 64% of what it gives
alone. A job of several cards needs a node to
itself, a card can hang, and eight processes need sixteen cores: `docs/aces_field_notes.md`
section 11 has all of it.

## 2c. The data stream (checked 1 Dec 2026)

Training reads the shards in order, so the stream has to be the same blend from start to end.

**Between sources it is.** Every document is drawn from the source that is furthest behind its
share of the tokens (`MixedStream._pick`), so the shares hold at every point, not only on
average. Measured: the first 3.3B tokens and the first 35.3B tokens both match the ten targets
to 0.01 point, and three 3M-token slices (at 0.1B, 19.0B and 34.9B) each hold about 3,000
documents of about the same rough makeup.

**Within sources**, read from the files' own columns at the start, at the 20B mark and at the
100B mark of what the run will use:

| Source | Share | Order of its files |
|---|---|---|
| dclm-baseline | 20% | shuffled: URLs and scores alike everywhere |
| Nemotron-CC-v2, three sets | 28% | none visible: same lengths and vocabulary in files 0, 19 and 48 (the files carry no URL or date) |
| stack-edu-code | 12% | 95 files read in turn, one row from each |
| finemath, infiwebmath | 8% | crawl years 2013 to 2024 mixed everywhere |
| finewiki-en | 5% | each file is a cross-section of Wikipedia, with a few 1,000-row pockets sorted by title |
| cosmopedia-v2 | 3% | audiences, formats and seed sources mixed everywhere |
| fineweb-edu-dedup | 24% | **in crawl-date order**: CC-MAIN-2013-20 at the start, 2015-40 at the 20B mark, 2016-44 at the 100B mark |

So a quarter of the stream moves forward in crawl date as the run goes. It is the same kind of
page throughout (median length 2,700, 3,000 and 2,500 characters at the three marks), but the run
never reads an educational web page crawled after 2016; later material comes from the other
sources. Left as it is, because the first 35B tokens are built this way: mixing the years for the
rest would change the stream partway through and cost a rebuild.

The one change of blend that is meant: from 80B tokens on, 40% of each step comes from the
decay-phase mix (`train.anneal`).

**Now and then one step is a single enormous document (found 5 Dec).** The stream is read in
order and a step is 1,048,576 tokens, so a document of a million tokens fills a whole step. The
step that ends as 4,774 is a number written out as `000,000,000,...` (15,000 different tokens in
the million, where an ordinary step has 37,000, and zlib leaves 8% of it where it leaves 63%):
a side run that trained on it logged a loss of 0.34 between steps at 2.5. The step that ends as
4,840 is a source file of `surnames.Add ("...")` lines: the main run logged 0.86 there, with a
gradient norm of 0.67 against the usual 0.12. Of the 451 steps logged between 500 and 5,000
(every tenth), that was the only one under 2.0, so about one step in a few hundred is of this
kind. Nothing is done about it in this run: the shards are built, one step among 95,367 moves
little, and the gradient is clipped at 1.0. A dip like that in the loss curve is the data and
not the model, and `data.loader.PackedShardDataset._read(step * 1048576, n)` with the tokenizer
shows what the step read. A build for a later run should cap the length of a document or drop
the ones that compress to almost nothing.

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
On 1 Dec the build was cancelled at 353 shards (35.3B tokens) to save CPU-hours (section 2a). It
resumes where it stopped when the same job is submitted again (now on 8 cores; then an hour or so
for the decay-phase shards, which need the finished build). The plan was to do that after the
presentation; since 4 Dec the run trains at 5B tokens a day and reaches the last shard about
10 Dec, so the build has to be finished before then. Resuming is safe while the run trains: the
build only writes new shard files and its own `progress.json`, the training list is replaced in
one move at the end and only ever grows, and the chat data that is already there is left alone
(`scripts/test_slurm_data.sh`). When the list has grown, move the run's stopping point (5.4).
Done on 4 Dec: the job ran from 02:26 to 13:50 CST on 8 cores (96 GB asked, 51 GB used at most,
91 core-hours billed, 3.2 cores busy on average). It wrote the remaining 64.7B tokens in 8 h 33 min
(2.1M tokens a second), replaced the training list (1,000 shards, 99.9B tokens; the first shard
stays the validation set) and built the decay-phase shards in 2 h 48 min (81 shards, 8.0B tokens;
their chat share took four passes over `data/sft.jsonl`). The stop was taken away that afternoon.
Training may start before the build ends. Once `data/shards/progress.json` lists 230 or more shards:

```bash
python scripts/holdout_shard.py --shards data/shards --train data/shards_train --val data/shards_val_ultra --val-first --from-progress
```

The first shard is the validation set for the whole run. Run the same line again when the build has
finished; it only adds shards to the end of the training list and refuses anything else.

**5.2 Launch test, 4 H100s for an hour** (as soon as the proxy shards exist; `gpu_debug` was drained):

```bash
MAXGPT_RUN=runs/launch_test MAXGPT_TRAIN_SHARDS=data/shards_proxy_train MAXGPT_VAL_SHARDS=data/shards_proxy_val \
MAXGPT_EVAL_EVERY=50 sbatch -A $A --cpus-per-task=8 -t 01:00:00 -J maxgpt-launchtest slurm/aces/pretrain.sbatch
```

Check as in `NAIRR.md` 6a: four GPUs in the `[train]` line, tokens per second, an evaluation and a
benchmark score at step 50, the clean stop 45 minutes in, a checkpoint. A four-card job may wait
a day or more (section 2a), so a one-card speed test answers the speed and core questions first
(a one-off job script kept beside its output in `runs/speedtest/` on the cluster: three ten-step
runs of `scripts/train.py`, on 4 cores, on 2 cores, and on 2 cores with 16-window micro-batches).
A real link on one card proves the rest.

**5.3 Proxy A/B.** Eleven one-card runs, 2 cores each (index 10 is the plain-mix data arm):
`sbatch -A $A --cpus-per-task=2 --mem=32G --array=0-10 slurm/aces/proxy.sbatch`.
Each run has the chain's watchdog (silent for 45 minutes: stopped, exit 6; tested by
`scripts/test_slurm_proxy.sh`), and a run that stopped early continues when its index is
submitted again. Then `python scripts/proxy_verdict.py --runs runs/proxy`. The rule is fixed in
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

**What was decided, 2 Dec 2026.** Four of the eleven runs had finished when the queue stopped
serving this account (section 2a: on 2 Dec about 100 jobs of users with two to three times our
fair share were ahead, and nothing of ours started for 22 hours). Held-out loss, mean of the last
three evaluations, and benchmark average:

| Run | Held-out loss | Benchmark average |
|---|---|---|
| `base` (3e-4), seed 0 | 2.7923 | 0.4124 |
| `base` (3e-4), seed 1 | 2.7898 | 0.4066 |
| `base` (3e-4), seed 2 (finished 6 Dec) | 2.7921 | 0.4050 |
| `lr_1e-3` | 2.7335 | 0.4112 |
| `lr_2e-3` | 2.7241 | 0.4184 |

The rule fixed beforehand needs three baseline seeds, and the third had not started. The run was
launched on two: their spread is 0.0025, both higher rates beat their mean by more than twenty
times that with the benchmark average intact, and `lr_2e-3` beats `lr_1e-3` by 0.009. By the
table above that sets `lr: 1.0e-3`, `weight_decay: 0.03`. This is a departure from the rule as
written (two seeds, not three), made because waiting had become open-ended. The other arms
(`peri_ln`, `peri_ln_noscale`, `relu2`, `lr_2e-4`, `lr_4.5e-4`, `plainmix`, the third seed) stay
queued at low priority and are reported when they finish; they ran at 3e-4, so a win there would
not have been stacked on 1e-3 untested in any case. The fine-tuning rates in 5.5 were written for
a 3e-4 peak and should be scaled with the new one.

**The third seed, 6 Dec 2026.** The third baseline seed finished on 6 Dec at 22:35 CST, as eight
one-card jobs of 55 minutes on an H100 over 28 hours (field notes, section 5). `proxy_verdict.py`
over the three seeds: baseline mean 2.7914 with a seed noise of 0.0013; `lr_1e-3` gains 0.0579 and
`lr_2e-3` gains 0.0673, both far more than two noise floors (0.0027), and neither loses on the
benchmark average (baseline 0.4080). `lr_2e-3` beats `lr_1e-3` by 0.0094, so the table above sets
`lr: 1.0e-3`, `weight_decay: 0.03`: the rule as written, on three seeds, picks the settings the run
has trained on since 4 Dec. The departure cost nothing. Both verdicts are kept on the cluster
(`runs/proxy/verdict_2026-12-02.json`, `runs/proxy/verdict_2026-12-06.json`). The six other arms
are still held in the queue.

**5.4 The main run**, queued as links of several sizes and lengths at once, with a pause step:

```bash
MAXGPT_PAUSE_AT_STEP=33376 bash slurm/aces/queue_run.sh -A $A 1@0:55:00 1 2 4
bash slurm/status.sh
```

A link is asked for as `<GPUs>` (two days, the partition's limit) or `<GPUs>@<time limit>`. Each
kind has its own job name (`maxgpt-ultra-g1`, `maxgpt-ultra-g1-55m`, ...), 2 cores per card, and
is told to stop a tenth of its limit before the end (5 to 15 minutes). The 55-minute links are
what starts on a busy day (2a); the two-day and multi-card links are in line for a lull.

The same run on the Intel cards (2d), which is where it trains since 4 Dec:

```bash
export MAXGPT_EXCLUDE=ac089,ac024,ac068   # nodes to keep off: a card of ac089 hangs, ac024 and ac068 each have one that is gone (4 Dec)
bash slurm/aces/queue_run.sh --no-pause --pvc -A $A 8 4@1-00:00:00 2@12:00:00 1@6:00:00
```

**The nodes to keep off are listed in `slurm/env.sh` on the cluster** (`export MAXGPT_EXCLUDE="..."`,
set there and from nothing else; `slurm/aces/env.example.sh` has the line). A link queues its
successors with the environment it has, and it reads that file when it starts, so a node written
there is avoided by every link queued from then on. The list in front of the command above
reaches only the links that command queues. Jobs that are already waiting keep the list they
were queued with: `scontrol update JobId=<id> ExcNodeList=<its list>,<node>` for each, and that
alone is not enough, because the next link such a job queues does not have it. (On 4 Dec ac024
was added to two waiting links that way; both queued themselves again that afternoon without
it, and a one-card job asked for at that moment would have been put on ac024, which sat idle
because of its fault.) Use real node names: sbatch refuses a whole submission over one name it
does not know ("Invalid node name specified"). A node of the other partition in the list is fine.

`--pvc` links are named `maxgpt-ultra-p<GPUs>`, train from `configs/ultra_pvc.yaml`, and count
each card for what it measured beside an H100 (31 hundredths for one card, 20 each for eight).
The limits are part of the plan: a link's claim on the run is its speed times the time it has
left, so the kinds that are easy to get again (one card starts within a minute) are given short
limits and cannot hold the run against a faster job, and the kinds that need a whole node get
long ones.

The plan of 30 Nov paused at 20B tokens (step 19,072). On 1 Dec the due date turned out to be
14 Dec and the pause moved to 35.0B (step 33,376): as far as the data built so far reaches.
On 4 Dec the rest of the data was built and the stop taken away: `runs/pretrain/PAUSE_AT` holds
`none`, and the run goes to its end at 100B. That file has to stay where it is: the links queued
before then still carry step 33,376 and hand it on to their successors.
Every 5B tokens the run keeps a permanent checkpoint (`milestone_00019072.pt` is 20.0B),
so the 20B model is still there to compare with later ones. The run writes a weights-only snapshot
every 250 steps and keeps the last 20, and a full checkpoint every 15 minutes and whenever it is
asked to stop. Every snapshot also stays in `runs/pretrain_archive/checkpoints/` (Max, 4 Dec: keep
the small ones too): the links that start after 4 Dec give each a second name there before the run
prunes it (`weights_archive: true`), and the ones written before that were linked by hand before
any was pruned, so the series is whole from step 250 on: 381 files of 4.1 GB over 100B tokens,
1.55 TB. `scripts/merge_weights.py --run runs/pretrain_archive` reads the folder like a run's own. When it reaches the pause step it leaves `PAUSED`, and queued links exit on their own.

How the kinds share one run (`slurm/pretrain_chain.sbatch`, tested by `scripts/test_slurm_chain.sh`
[11] to [33]): the run folder holds `LOCK/owner`, the job that trains, with its GPU count, the
end of its time limit and what one of its cards is worth. A job that starts measures itself
against the one in charge by speed (cards times their worth) and by what each can still give the
run (speed times seconds left):

- with at least the speed of the one in charge, it asks for the run when it can give half as
  much again, and at least 15 minutes per GPU more (`MAXGPT_RENEW_GAIN`): the trainer in charge
  checkpoints (the same `STOP` file the time limit uses), the newcomer waits up to 30 minutes
  and carries on from that checkpoint;
- with less speed it never asks, however much longer it could go on. When the one in charge ends
  within half an hour (`MAXGPT_WAIT_END`) it stays, signs `WAITING`, and has the run the moment
  that job has finished by itself;
- otherwise it exits at once and queues itself again for the moment a link like it would be of
  use (for a slower link, half an hour before the faster one's time ends), six hours at the latest.

So a two-day link takes over from a 55-minute one of no more speed, a four-card link from a
one-card link, a link of the same kind renews the run once the one in charge is a third of the
way through its limit, and four Intel cards never cut short the last hours of eight. (Until
4 Dec the second rule did not exist, and a fresh slower link could have done exactly that.) A
job that does not know its limit (outside Slurm) falls back to "the bigger job wins".

Before a job asks a working trainer to stop, it shows that it can train. `MAXGPT_PREFLIGHT` (set
in `slurm/env.sh` to `python scripts/gpu_preflight.py --min-free-gb 60`, 40 on the Intel cards)
must pass: every card answers within two minutes and is empty. The same check runs before a job
trains a run it found free, and before a job stays to wait for one: a card that hangs would
otherwise hold the run until the watchdog. And with `MAXGPT_DRYRUN_STEPS=2` a job with several cards first runs the
trainer for two steps in a folder of its own, unless a job of its size has trained this run
before (`RAN.g<GPUs>` in the run folder). A trial that fails leaves `TRIAL_FAILED.g<GPUs>` and
the job leaves (exit 8); the trainer in charge never notices. A job that did take the run over
and then got nowhere leaves `NO_TAKEOVER.g<GPUs>`, which keeps jobs of its size from asking again
until one of them has trained an idle run or the file is deleted.

A lock left by a job the scheduler no longer knows is cleared; a scheduler that does not answer
is never read as "gone". A watchdog in every link stops a trainer that has logged nothing for 45
minutes (exit 6), so a hung process cannot burn the rest of the limit.

**The links keep the queue stocked themselves**, because nobody may be watching (a laptop that
sleeps takes every local watcher with it). A link queued by `queue_run.sh` is handed that same
command (and its own limit, when that is not two days), and:

- a link puts its successor in line when it starts, parked until the moment it could take over
  (a third of the way through the limit, six hours at the latest), so the run is renewed in the
  first opening after that and a link that is killed without a word is still followed;
- a link that stops at its time limit, stalls or crashes queues one more of its kind (unless one
  is waiting) and lets the waiting links of the other kinds start as soon as they can;
- a kind that already has a link waiting is not queued twice;
- nothing is queued once the run is finished, paused (`PAUSED`) or halted, when the file
  `NOQUEUE` is in the run folder, or after three links in a row that made no progress (the
  count is in `STRIKES`; delete it after fixing the cause).

So the run stops by itself at the pause step and nowhere else. `queue_run.sh` refuses to queue
a run unless it is told where it stops (`MAXGPT_PAUSE_AT_STEP=...` in front, or `--no-pause`).
The pause step is also what keeps the run inside the data that exists: the loader starts over at
the first shard when it runs out, so never set it past the tokens in `data/shards_train`
(35.2B on 1 Dec, when step 33,376 was 35.0B; 99.9B since 4 Dec, of which the whole run reads
92.2B, beside 7.8B of the 8.0B decay-phase tokens: the finished data needs no stop).

**Moving the pause step of a run that is under way.** Every link hands its own setting on to its
successors, so the queue alone would keep the old step for ever. A file does it instead:

```bash
echo 76293 > runs/pretrain/PAUSE_AT      # a step (76,293 is 80.0B tokens), or the word: none
touch runs/pretrain/STOP                 # the link that is training keeps the step it started with: end it cleanly
```

Every link that starts from then on reads `PAUSE_AT` in place of its own setting; the link that
was stopped queues its successor and wakes the others, and whichever starts first carries on
from the checkpoint. A file that holds neither a step nor `none` is reported and not obeyed.

**Getting in line before the settings are final.** A file named `HOLD` in the run folder keeps
every link from training: a link that starts while it is there leaves at once and queues itself
again for an hour later. The big jobs wait a day or two, so they can be queued under a hold while
the proxy runs finish:

```bash
mkdir -p runs/pretrain && echo "settings not final" > runs/pretrain/HOLD
MAXGPT_PAUSE_AT_STEP=33376 bash slurm/aces/queue_run.sh -A $A 2 4
# when configs/ultra_h100.yaml is final (committed and pulled):
rm runs/pretrain/HOLD && MAXGPT_PAUSE_AT_STEP=33376 bash slurm/aces/queue_run.sh --wake -A $A 1@0:55:00 1
```
To stop everything by hand: `touch runs/pretrain/NOQUEUE`, then `scancel` the links (`squeue -u
$USER`). `--once` queues links that do not queue successors.

Exit codes: 0 done, paused, handed over or nothing to do; 3 a halt file; 4 the trainer in charge
did not hand over; 5 the scheduler did not answer; 6 stalled; 7 lost the lock; 8 the check or the
trial before a take-over failed.

**5.5 The demo model.** Both routes fine-tune on `data/sft.jsonl`, which the data job writes only
after the last shard. With the build stopped early, make it on its own first (a small CPU job or
the login node): `python scripts/prepare_data.py --config configs/ultra_h100.yaml --posttrain-only`.
The comparison points are 20B, 50B and 100B tokens (Max, 1 Dec), and nothing in between is
benchmarked or fine-tuned. The run does not stop at 20B or 50B, and it keeps only its newest 20
weight snapshots, so at steps 19,072 and 47,680 it sets the snapshots of that moment aside in
`runs/pretrain/kept/step_000XXXXX/` (`weights_keep_at_steps`; hard links, 88 GB each). Route A
reads that folder like a run's own. The full checkpoints `milestone_00019072.pt` and
`milestone_00047680.pt` are kept as well, for the benchmark suite and for route B.
Route A, for 20B (for 50B put 47680 in both places):

```bash
python scripts/merge_weights.py --run runs/pretrain/kept/step_00019072 --upto 19072 --window-steps 1000,2000,4000 --out-dir runs/demo_merge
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

On the Intel cards the 15B branch was started like this (6 Dec, with `A` the account):

```bash
# 1. The copy, as a CPU job of 2 minutes (the checkpoint is 9 GB). The cpu partition refuses a job that
#    does not say --nodes or --ntasks. The job script: cd to the repository, source slurm/env.sh, then
python scripts/branch_run.py --from runs/pretrain/checkpoints/milestone_00014304.pt --to runs/demo20 --config configs/ultra_pvc_demo20.yaml
# 2. Its links: job names, config and compile cache of its own, and off the two nodes of four linked cards,
#    which the main run may want. MAXGPT_EXCLUDE here is the list in slurm/env.sh plus those two.
MAXGPT_NAME=maxgpt-demo20 MAXGPT_RUN=runs/demo20 MAXGPT_PVC_CONFIG=configs/ultra_pvc_demo20.yaml \
MAXGPT_SIDE_CACHE=<project space>/cache/inductor-side MAXGPT_EXCLUDE_ALSO=ac081,ac085 \
MAXGPT_EXCLUDE=<the list>,ac081,ac085 bash slurm/aces/queue_run.sh --no-pause --pvc -A $A 4
```

`slurm/env.sh` reads the last two openings (`slurm/aces/env.example.sh`): a link hands them on to its
successors with the rest of its environment, and the main run never sets them.

**5.6 Pick, and bring it home.** Score each candidate with `scripts/eval_suite.py`, read the same
ten prompts on each, keep the better. Export weights only (4.4 GB) and copy it to the Mac:

```bash
python -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); torch.save({'model':c['model'],'step':c['step']}, sys.argv[2])" runs/sft_merge/checkpoints/<last>.pt ultra-20b-chat.pt
```

**5.7 After the presentation.** `python scripts/branch_run.py --from runs/pretrain/checkpoints/milestone_00019072.pt --to x --config configs/ultra_h100_demo25.yaml --verify-only`
proves the checkpoint is unchanged. Put the new stopping point (or `none`) in
`runs/pretrain/PAUSE_AT`, delete `runs/pretrain/PAUSED`, and queue links again.

## 6. Dates

The presentation is on Mon 14 Dec 2026. One H100 does 3.6B tokens a day and eight Intel cards
about 5.2B, so 20B tokens is about four days on the eight Intel cards the run has had since 4 Dec.

| When | What |
|---|---|
| Mon 30 Nov | Access, free setup, data job. Done. |
| Tue 1 Dec | Data to 35B tokens. Four proxy runs started 15:44 to 16:25 CST and finished that night. |
| Wed 2 Dec | Learning rate set from those four (5.3). The real run queued as two-day links of 1, 2 and 4 cards at 14:00 CST. |
| Wed 2 and Thu 3 Dec | Nothing started (2a). |
| Thu 3 Dec, night | The run requeued with 55-minute links beside the long ones (5.4). The trainer ported to the Intel cards (2d). |
| Fri 4 Dec, 00:21 CST | **The run started**, on one Intel card; on eight from 01:06. |
| Fri 4 Dec, 14:10 CST | The data is complete (5.1) and the stop at 35.0B is gone: the run goes on to 100B. |
| about Mon 7 Dec, evening | 20B tokens, if the run keeps eight Intel cards: it was at 2.9B on 4 Dec at 14:00 CST and did 5.4B a day measured over that day (less with fewer cards: 2d). |
| about Sat 12 Dec, night | 50B tokens at the earliest, and only without a single gap: too close to the demo to count on. |
| Sat 12 Dec, night | The newest 5B milestone becomes the demo checkpoint, whatever it is. |
| Sun 13 Dec | Merge (route A) or decay branch (route B), fine-tuning, scoring, copy to the Mac. |
| Mon 14 Dec | Presentation. |

Routes A and B work from any 5B milestone with the matching branch config. Route B needs the
decay-phase shards, which exist since 4 Dec (`data/shards_anneal`, 8.0B tokens).

## 7. Still unknown

Whether four H100s give four times one card's speed here (no multi-card H100 job has started
yet; on the Intel cards four give 3.5 times and eight give 5.1 times, section 2d). The installed PyTorch build (CUDA 13.2) works
with the driver on ac045; in case another node's driver is older, a second environment with the
CUDA 12.6 build sits beside the first, and `slurm/env.sh` on the cluster switches a job to it
when the default build cannot use the GPU. Whether ACCESS service units expire
with the Texas A&M fiscal year. How long a 4.4 GB copy through the jump host takes (the documented
route for large files is the Globus collection "ACCESS TAMU ACES DTN").

Answered since 29 Nov: the proxy carried 510 GB from Hugging Face without trouble; the Python
module is `GCCcore/13.3.0 Python/3.12.3`; every source opens with the field `text`; a job's script
is read from the repository when the job starts, so a `git pull` changes what queued jobs run.
Answered on 4 Dec: the shared compile cache works across jobs (on the Intel cards a link trains
15 to 60 seconds after its model is built); a 9.15 GB checkpoint is written without a visible dip
in the logged speed; a hand-over from one link to another (one card to eight) cost 75 seconds
from the request to the new link's start, plus that link's own start-up; a benchmark pass for
the real model takes 98 seconds on one Intel card; whole eight-card Intel nodes were to be had
by day as well (five test jobs started within seconds, though another user's one-card job can
hold the last free one for hours), whole four-card nodes were scarce; the
data build for 35B to 100B took 11.4 hours on 8 cores (91 core-hours), so the run goes on past
35B without a stop.
