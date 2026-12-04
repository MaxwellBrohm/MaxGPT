# TAMU ACES field notes (H100s)

Everything learned while putting MaxGPT-Ultra on TAMU ACES, 30 Nov to 2 Dec 2026, written so the
next project on this cluster (MaxGPT-Planck, or anything else) does not have to find it out again.
Each line is something that was measured or that happened; where it was only read in the site's
documentation, or is still unproven, the line says so. Account numbers, user names and paths that
identify the allocation are left out on purpose (`<account>`, `<user>`, `<project>`).

Keep this file current: add a dated line whenever something new is measured or breaks.

## 0. Start here (a new project, in order)

1. Get on the cluster (section 1). Budget 20 minutes the first time.
2. Make your own folder in the project space and `chmod 700` it; clone the repository there.
3. Build the Python environment on scratch, after loading the modules (section 3).
4. Copy `slurm/aces/env.example.sh` to `slurm/env.sh` and source it in every job.
5. Run the CPU tests on the login node. It is free and catches most setup mistakes.
6. Measure before planning: one 30 to 60 minute one-GPU job that prints the driver, runs the real
   model for a few steps and logs tokens per second and peak memory (section 7 shows how).
7. Read section 5 before choosing job sizes. On this cluster the queue, not the hardware, sets
   the schedule.
8. Give every job its own stop conditions (section 8). Nothing that watches from a laptop counts.

## 1. Access

- Sign in at `https://portal-aces.hprc.tamu.edu` with the ACCESS account (the login page is
  CILogon; pick ACCESS CI). The person signs in; nothing else can.
- SSH needs a certificate, not a password. In the portal: Utilities, then **sshca**. Every load
  of that page issues a new key pair and a certificate valid for 49 hours, written on the cluster
  to `~/.ssh/aces/id_aces_tamu` and `id_aces_tamu-cert.pub`. Copy both to `~/.ssh/` on the laptop
  and `chmod 600` them. The portal's file browser can download them; with a still-valid older
  certificate, `scp` over the existing connection is simpler.
- Two hops: `aces-jump.hprc.tamu.edu` on port **8822**, then `login.aces.hprc.tamu.edu`. With the
  same `IdentityFile` in both `Host` blocks and `ProxyJump` in the second, `ssh aces` works in
  batch mode.
- The first certificate was refused for 13 minutes after it was issued ("Permission denied
  (publickey)" with a valid certificate), then worked. A renewal two days later was accepted at
  once. If a fresh one is refused, wait before debugging.
- Renewal is every other day and needs the portal sign-in. The portal session itself expires
  within a day. Keep the previous pair until the new one has been seen working, and do not leave
  a browser tab parked on the sshca page (a reload issues another pair).
- Reachable from the United States only (site documentation).
- Login nodes: internet access, 8 cores, one hour of CPU time per process, bash 4.4.20. Enough
  for cloning, pip, CPU tests, small file work. Not for tokenizing or anything long.

## 2. Storage

| Place | Size | Use |
|---|---|---|
| `$HOME` | 10 GB, 10,000 files | nothing big, ever; `~/.triton` appears here by itself |
| `$SCRATCH` (`/scratch/user/<user>`) | 1 TB | the virtual environment, pip and compile caches |
| `/scratch/group/<project>` | 5 TB, shared with the whole allocation | repository, data, runs; make `<user>/` and `chmod 700` it |

- All of these are Lustre, mounted with `flock`: file locks work across nodes, hard links work,
  `mkdir` is atomic. A lock folder made with `mkdir` is a safe way to let one job at a time own
  something.
- A job gets `TMPDIR=/tmp/job.<id>`, private to it and gone when it ends. Anything cached there
  is rebuilt by the next job.

## 3. Software

- Always `module purge; module load GCCcore/13.3.0 Python/3.12.3` **before** activating a virtual
  environment built with that Python. Without it: `ImportError: libssl.so.3`. Python modules from
  3.10 to 3.13 exist.
- Compute nodes reach the internet only after `module load WebProxy`. With it, a job downloaded
  476 GB from Hugging Face in about 9 minutes.
- `pip install torch` in December 2026 gives 2.15.0 built for CUDA 13.2. It works with the H100
  nodes' driver (580.196.07, seen on ac045). A second environment with 2.14.1 built for CUDA 12.6
  is kept as a fallback, and the job settings switch to it when
  `python -c "import torch; torch.zeros(1, device='cuda')"` fails.
- Put a Hugging Face token in `~/.bashrc` on the cluster (the person does this; a job inherits it
  from the shell that submits it) and point `HF_HOME` and `PIP_CACHE_DIR` at scratch.
- `torch.compile` with `max-autotune` spends the first step tuning kernels: 15 minutes for a 1.1B
  model, 23 minutes for a 176M one, into a cache under `TMPDIR`, so every job paid it again. A
  second run inside the same job started in 34 seconds. `TORCHINDUCTOR_CACHE_DIR` now points at a
  folder on scratch shared by all jobs and ranks (1.8 GB after one run). That later jobs really
  start fast from it is **not yet confirmed**.

## 4. Hardware and what it costs

- H100 nodes on 1 Dec 2026: ac041 (7 cards), ac045 (8), ac049 (4), ac055 (4, draining), ac096
  (2, drained); the `gpu_debug` node was drained too. So about 19 usable H100s for everyone. They
  are the **PCIe** model (81.6 GB), slower than the SXM model most published numbers use. Each
  node has 96 cores and 488 GB. There are also two nodes with two A30s each.
- 1 ACCESS credit = 8 ACES service units (SU). A job costs, per hour,
  `max(cores, memory / 488 GB x 96) + 128 per H100`. Memory counts as cores.

| Job | SU per hour |
|---|---|
| 1 H100, 2 cores, 32 GB | 134 |
| 1 H100, 2 cores, 64 GB | 141 |
| 2 H100s, 4 cores, 96 GB | 275 |
| 4 H100s, 8 cores, 160 GB | 544 |
| a whole CPU node (96 cores) | 96 |

- That is about 17 credits per H100 hour, against about 133 on Purdue Anvil AI or NCSA DeltaAI
  (ACCESS exchange calculator, 30 Nov). The price of the cheap hour is the queue.
- `myproject -m` shows the balance. Charges post when a job ends; waiting jobs are not charged.

## 5. The queue

Partitions: `gpu` (2 days at most, default 30 minutes, ask with `--gres=gpu:h100:N`), `cpu`,
`gpu_debug`. Site commands `gpuavail` and `maxconfig -f <script>` are in the documentation.

**Measured waits.** `sacct -a` shows every user's jobs, so real waits can be read instead of guessed:

```bash
sacct -a -r gpu -S <date> -X -n -P -o User,ReqTRES,Submit,Start,Elapsed,State,Timelimit,NodeList
```

| Job size | Started 21 Nov to 1 Dec | Median wait | Slowest quarter |
|---|---|---|---|
| 1 H100 | 3,528 | 5.3 h (a third under 1 h) | 19 h or more |
| 2 H100s | 206 | 7.6 h (12 h for jobs that ran 4 h or more) | 25 h or more |
| 4 H100s, limit of 2 h or less | 2 | 1.2 and 2.5 h | |
| 4 H100s, long | 1 | 64 h | |

Through November, four-card jobs with a limit of 16 hours or more waited 14 hours to 12 days.
Our own jobs on 1 Dec: five one-card jobs started after 5.5 to 6.3 hours; seven more submitted
at the same minute were still waiting after 13 hours; a one-hour four-card job was still waiting
after 15 hours. CPU jobs started within seconds to 50 minutes.

Then it got worse: from 1 Dec 16:25 to at least 3 Dec 18:25 (two days) none of our jobs started at all,
neither the one-card ones nor the bigger ones. About 100 to 140 eligible jobs sat ahead, from users
with priorities of 224,000 to 301,000 (fair share 0.43 to 0.58) against our 135,000 (0.24), most of
them submitted in batches of 15 to 39 one-card jobs. Waiting does not close that: age adds about
3,600 points a day. A class's exchange of credits into ACES, submitted 2 Dec, had posted by the
evening of 3 Dec.

**Why.** The backfill scheduler plans one day ahead (`bf_window` is the default) while jobs may
run two, so a long multi-card job gets a reserved start only at the very top of the queue.
Otherwise each card that frees up goes to one of the couple of hundred one-card jobs waiting.

**Priority** is `500,000 x fair share + age (149 points an hour, 100,000 after 28 days) + small
terms` (more cards or cores add a few hundred points). Fair share is a rank over all 3,300 users
by recent use, half-life 14 days, and the use that counts is **CPU-seconds only**: Slurm's
`billing` here equals the core count; GPUs and memory do not enter. A small new account falls
fast: 1,070 CPU-hours (one 96-core node for 11 hours) took us from 1.0 to 0.24, which was 17th
of 162 eligible jobs; the table from `sshare` put 1.5 times that use at about 0.15, near 115th.
Users a few hundred points apart are separated by dozens of jobs.

**The scheduler's own estimates are not predictions.** `sbatch --test-only` said a four-card job
would start in 6.5 hours and a one-card job in two days; the opposite happened. `squeue --start`
for one job moved between 5 PM, 2 AM and 5 AM during one afternoon; the job started at 3:42 PM.

**What follows.**

- Do CPU-heavy work (tokenizing, preprocessing) only as far as needed, and know that it pushes
  every later job back. Do it after the GPU jobs are queued if the order allows.
- Ask for 2 cores per card. A training process with memory-mapped data ran exactly as fast on 2
  cores as on 4 (41,900 against 42,000 tokens per second).
- Anything that must start soon goes in as one-card jobs. Short limits help: the cluster starts
  dozens of one-card jobs with limits under an hour, every hour.
- Never plan a date around a four-card job. Queue it early and let a smaller job work meanwhile.
- Packing four independent runs into one four-card job is the wrong idea here (it was planned on
  1 Dec from a `--test-only` estimate and dropped when the records were read).
- Useful: `squeue -p gpu -t PD -h -o "%Q %u %b %l %r" | sort -rn | head -30` (who is ahead),
  `sprio -j <job>` (where a priority comes from), `sshare -U -l` (own fair share),
  `sshare -a -P -n -o Account,User,NormShares,RawUsage,FairShare,LevelFS` (everyone's).

## 6. Things Slurm and the site do that are easy to trip over

- `sbatch` is a site wrapper (`/sw/local/bin/sbatch`; it prints the account balance). An argument
  with spaces does not survive it: `--wrap='echo a b'` fails with "Script arguments not permitted
  with --wrap". Environment variables with spaces in their values do survive. Use script files.
- `sbatch --test-only` from inside a job fails ("allocation failure"). A real `sbatch` from
  inside a job works, and the child gets its own cores, memory and `TMPDIR`. A job script can
  therefore queue its successor.
- Slurm keeps a copy of the script that was submitted, but whatever that script `exec`s or
  sources is read when the job **starts**. With thin header scripts that `exec` the real one, a
  `git pull` changes what every waiting job will run. That is handy and dangerous.
- A user may lower a waiting job's priority (`scontrol update JobId=<id> Nice=300`, also per
  array task as `<array>_<i>`), lower its core count (`NumCPUs=8`), and pull its begin time in
  (`StartTime=now`); all three were done here. Raising a time limit or lowering `Nice` is not
  allowed (standard Slurm; not tried). `Nice` is how to order your own jobs when they will not
  all start together.
- `--begin=now+6hours` parks a job; it is not in line until then.
- `--dependency=singleton` runs one job of a given name at a time. A finished job answers
  `squeue -j <id>` with "Invalid job id specified" about a minute after it ends; a controller
  hiccup answers with "Socket timed out". Do not read the second as the first.
- `--signal=B:USR1@900` sends USR1 to the batch shell 15 minutes before the limit. The shell must
  be the script itself (`exec bash real_script`), and `wait` returns early when the trap fires,
  so loop on it.
- Job output goes where `--output` says, relative to the folder `sbatch` was run from. That
  folder has to exist (standard Slurm; here `logs/` was always made first).

## 7. Measured performance

One H100 PCIe, PyTorch 2.15, bf16, `torch.compile`, sequence length 2,048:

| Model | Micro-batch | Tokens per second | Peak GPU memory |
|---|---|---|---|
| 1.09B parameters (2048 wide, 22 layers) | 8 | 42,000 | 48 GB |
| same | 16 | does not fit (out of memory at 79 GB) | |
| 176M parameters (768 wide, 22 layers) | 16 | 152,000 (133,000 to 159,000 between cards and nodes) | not measured |

- GPU utilization 100% in both core settings, so the card is the limit, not the data path.
- Four cards with DDP: **not measured yet** (the four-card job had not started by 2 Dec).
- A benchmark pass of about 5,000 multiple-choice items on the 176M model: 35 to 75 seconds.
- Tokenizing with 96 cores: 2.6 to 3.4 million tokens per second, about 30,000 per core.
- The speed test that produced the first table is a 55-minute one-card job that runs the trainer
  three times for ten steps with a row logged per step, samples `nvidia-smi` every 5 seconds for
  peak memory, and pins the second and third runs to two cores with `taskset`. Copy the idea:
  it answered speed, memory, core count and micro-batch size for 90 SU.

## 8. What went wrong, and the rule each one left behind

| What happened | Cost | Rule |
|---|---|---|
| A script printed its last line and never exited: Python's shutdown waited on the threads of open `datasets` streaming readers. Nothing noticed for 8.5 hours. | 835 SU | End such scripts with a flush and `os._exit`; put `timeout` around steps with a known length; a watcher must flag a log that stops growing, not only errors. |
| The watcher lived on a laptop that went to sleep with its lid closed. A build meant to stop at 25B tokens ran to 35B. | 90 CPU-hours of queue priority | A stop condition, a spending limit or a stall check belongs in the job. Every training job now carries a watchdog that kills a trainer silent for 45 minutes. |
| A plan was built on `sbatch --test-only` estimates. | half a day | Read `sacct -a` before deciding job sizes. |
| The laptop-side stall check read the job's log, but the trainer writes progress to `metrics.jsonl`. | a false alarm | Watch the file that actually changes. |
| A test that passed on the laptop failed on the cluster because `slurm/env.sh` had exported settings into the shell. | minutes | Tests unset every project variable first. |
| A helper used a `sed` alternation that only GNU sed understands. | caught by a test | Shell that must run in two places is tested in both (bash 3.2, 5.3 and the cluster's 4.4). |
| The data loader starts again at the first shard when the data runs out. | none yet | A run on a partly built dataset needs a stop step inside the built tokens. |
| One source of a ten-source mix turned out to be in crawl-date order. | none | Sample each source at its start and far into it before building. |

## 9. What can be copied from this repository

| File | What it gives a new project |
|---|---|
| `slurm/aces/*.sbatch` | thin header scripts with the ACES resource lines; each `exec`s a generic script |
| `slurm/aces/env.example.sh` | modules, proxy, environment, caches on scratch, the shared compile cache |
| `slurm/pretrain_chain.sbatch` | a resumable training job: clean stop before the time limit, one trainer per run folder (lock), a bigger job takes over from a smaller one, a watchdog, a `HOLD` file, and links that queue their own successors |
| `slurm/aces/queue_run.sh` | queue one link per job size with 2 cores per card; refuses to queue a run with no stopping point |
| `slurm/proxy_ab.sbatch` | an array of short one-card experiments with the same watchdog and a time limit on scoring |
| `slurm/data_build.sbatch` | a resumable CPU build that two copies can never run at once |
| `scripts/test_slurm_chain.sh`, `scripts/test_slurm_proxy.sh` | how to test job scripts without a cluster: stand-ins for the trainer, `squeue`, `sbatch` and `scontrol` |
| `ACES.md` | the Ultra runbook: budget, dates, the launch steps, the data stream check |

## 10. Notes for small-model work (Planck)

- Short one-card jobs are what this queue serves best, which is what small experiments are.
  Keep each job under an hour where possible and submit them as an array.
- Order an array with `Nice` so the runs that decide something start first.
- Share the compile cache, or skip `max-autotune` for runs of a few minutes: tuning took 23
  minutes for a 176M model, longer than many small runs.
- Measure tokens per second once per model size before sizing an array; do not scale the
  numbers in section 7 by parameter count.
- The speeds above came with 16 x 2,048-token micro-batches; a small model can fill far more of
  the 80 GB.
