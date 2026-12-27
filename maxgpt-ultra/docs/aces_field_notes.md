# TAMU ACES field notes (H100s and Intel GPUs)

Everything learned while putting MaxGPT-Ultra on TAMU ACES, from 30 Nov 2026 on, written so the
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
7. Read section 5 before choosing job sizes and time limits. On this cluster the queue, not the
   hardware, sets the schedule, and a job of an hour starts on days when a job of a day does not.
   Then read section 11: the cluster's Intel GPUs are a third as fast as an H100 each, and a
   one-card job on them starts within a minute.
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
- **The limit that is reached first on `$SCRATCH` is the number of files, not the bytes.**
  `showquota` prints both. After five days this project had 31.8 GB of its terabyte and 248,299
  of its 250,000 files: three Python environments at about 33,000 files each (and a directory
  counts like a file), an H100 compile cache of 29,000 and an Intel compile cache of 93,000. On
  the Intel cards every compiled kernel leaves about nine small files (Triton's `json`, `ttir`,
  `ttgir`, `llir`, `spv`, `zebin`, `source`), and an autotuned compile writes thousands of them.
  At the limit a write fails with `OSError: [Errno 122] Disk quota exceeded`, the compile step
  gives up, and the job runs uncompiled or stops. The project space allows 500,000 files and is
  the place for caches that grow: a cache can be copied there and a link left at the old path
  (`cp -a`, compare counts, rename the original aside, `ln -s`, remove the original). Keep the
  caches of test and side jobs apart from the cache the long run starts from.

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
- An Intel GPU Max 1100 (the `pvc` partition, section 11) costs 30.56 SU per hour plus the same
  cores-or-memory term (measured: one card, one core, 48 GB for 1,284 s was charged 14.27 SU).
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

**Short jobs start when nothing else does (measured 3 Dec).** In those same 52 hours 714 H100 jobs
did start. 143 of them belonged to accounts at or below our priority (130,000 to 138,000, one at
82,000), and every one of those had a time limit of two hours or less:

| Limit of a low-priority one-card job | Started in 52 h | Median wait |
|---|---|---|
| 20 minutes or less | 105 | 2.8 h |
| 21 to 60 minutes (almost all 55) | 35 | 13.7 h |
| 61 minutes to 2 hours | 2 | 7.8 h |
| over 2 hours (ours: 8 h, 24 h, 48 h) | 0 | |

Middle-priority accounts (224,000 to 240,000) started jobs of 4 and 8 hours after 5 to 6 hours,
and high ones started two-day jobs within about 20 minutes. On the three quieter days before (28
to 30 Nov, the end of a holiday weekend), low-priority accounts also got jobs of 70 to 300 minutes
and of one and two days started: 150 to 280 low-priority starts a day against 16 to 122 on the
tight days. The openings that 55-minute jobs of those accounts got in the 52 hours (34 of them)
would have carried one job of ours at a time through about a fifth of that time, had it been
ahead of them in line. None of it was used, because every job we had queued was long.

**Measured later (5 and 6 Dec).** One small test run of ours was finished that way: eight one-card
jobs of 55 minutes, chained under a job name of their own (`afterany` with `singleton`, each job
resuming the run from its checkpoint). They started at 18:34 on 5 Dec and at 03:55, 05:19, 09:21,
11:07, 13:21, 16:19 and 22:17 on 6 Dec, so the wait between one job's end and the next start was
0.6 to 8.6 hours (middle value 2.2 hours). Six hours of training took 28 hours on the clock.

**Why.** The backfill scheduler plans one day ahead (`bf_window` is the default) while jobs may
run two, so a long multi-card job gets a reserved start only at the very top of the queue.
Otherwise each card that frees up goes to one of the couple of hundred one-card jobs waiting.
A job is started out of turn only when it will have ended before the jobs ahead of it are due
(the plan is made in 10-minute steps, `bf_resolution=600`), so the shorter the limit, the more
gaps it fits. `SchedulerParameters` also has `bf_max_job_user=30`: backfill looks at no more than
30 waiting jobs per user.

**A card can be stranded by cores.** On 2 to 3 Dec one node with 7 cards ran six one-card jobs
that each asked for 16 cores: 96 of 96 cores taken, and the seventh card sat unused for a day
(`scontrol show node <node>` shows `CPUAlloc`, and `AllocTRES` against `CfgTRES`). A job that asks
for few cores and little memory fits where others cannot; a job that asks for many can lock a card
away from everyone.

**Limits per user** (QOS `normal`, the only one an ACCESS account gets; `sacctmgr show qos`): 10
H100s, 2 A30s, 1,000 cores in use at once, 40 running jobs, 90 submitted. No QOS adds priority
(its weight is 0), so there is nothing to ask for at submit time.

**Priority** is `500,000 x fair share + age (149 points an hour, 100,000 after 28 days) + 10,000
for the partition + small terms` (job size about 220 to 235 points for 2 to 8 cores, about 180
per GPU; `sprio -u $USER` lists the parts). Fair share is a rank over all 3,300 users
by recent use, half-life 14 days, and the use that counts is **CPU-seconds only**: Slurm's
`billing` here equals the core count; GPUs and memory do not enter. A small new account falls
fast: 1,070 CPU-hours (one 96-core node for 11 hours) took us from 1.0 to 0.24, which was 17th
of 162 eligible jobs; the table from `sshare` put 1.5 times that use at about 0.15, near 115th.
Users a few hundred points apart are separated by dozens of jobs. A fresh job of ours enters
at about 131,400.

**Fair share is a cliff, not a slope (measured 3 Dec).** Every account has the same share (1 of
896), so an account's place is simply its decayed core-hours, least first, and a user's factor
is the fraction of all 3,351 users who sit in accounts that have used more. 2,222 users have
used nothing. From `sshare -a` on 3 Dec (accounts are the lines with no user; `RawUsage` is
decayed core-seconds):

| Account's decayed use (core-hours) | Fair share | Priority of a new job |
|---|---|---|
| about 100 | 0.54 | about 282,000 |
| about 250 | 0.49 | about 255,000 |
| about 830 | 0.42 | about 222,000 |
| 865: one account with 541 users | | |
| 980 to 1,240 (ours was 1,116) | 0.23 to 0.25 | 126,000 to 135,000 |
| about 1,700 | 0.15 | about 85,000 |
| about 4,200 | 0.12 | about 68,000 |

One account with 541 users sat at 865 core-hours. An account just under it outranks 541 more
users than an account just over it: 0.42 against 0.24, which on this cluster is the difference
between jobs of 4 to 8 hours starting after about 5 hours and nothing over an hour starting at
all. That account's use was steady (it added about as much as it lost to decay). Use decays by
4.8% a day, so from 1,116 core-hours it takes about 5 days without new use to get under 865,
and every core-hour used in that time adds about half an hour to the wait. The numbers will
have moved by the time anyone reads this; the shape will not. Find the cliff before spending:

```bash
sshare -a -P -n -o Account,User,RawUsage,FairShare | awk -F'|' '$2=="" {print $3/3600, $1}' | sort -n   # accounts by core-hours
sshare -a -P -n -o Account,User | awk -F'|' '$2!="" {n[$1]++} END {for (a in n) if (n[a] > 50) print n[a], a}'   # the big ones
```

What this means in practice: the whole budget above that cliff was about 850 core-hours of
14-day use, which one 96-core node spends in nine hours (our data build spent 1,223). A one-card
training job with 2 cores burns 48 core-hours a day, more than an account at 865 loses to decay
(42 a day), so it cannot both train around the clock and stay above the cliff; with 1 core per
card (24 a day) it can.

**Ask for the cores a job uses, and check afterwards.** Usage is billed on the cores a job
holds, not the ones it keeps busy. `sacct -j <job> -o Elapsed,AllocCPUS,TotalCPU,CPUTimeRAW` shows
both. Ours, read on 3 Dec:

| Job | Cores held | Cores busy on average | Billed core-hours |
|---|---|---|---|
| data build, 35B tokens in 4 h | 96 | 6.7 (27 CPU-hours in all) | 388 |
| the rest of that build on 4 Dec: 64.7B tokens in 8.6 h, then 8.0B decay-phase tokens in 2.8 h | 8 | 3.2 (36 CPU-hours in all) | 91 |
| the first data job, which hung after its downloads | 96 | 0.04 | 835 |
| proxy training run, 6 h | 2 | 1.0 | 12 |
| speed test of the real model, 40 min | 4 | 1.2 | 2.7 |

The data build is one Python process that reads, mixes and packs on a single thread and hands
only the tokenizing to the other cores, so 96 cores bought almost nothing over 8: the same
build on 8 cores would have been billed about 100 core-hours instead of 1,223, and the account
would never have crossed the cliff. (Measured on 4 Dec: on 8 cores the build wrote 2.1M tokens a
second against 2.4M on 96, used 51 of the 96 GB it asked for, and was billed 91 core-hours for
twice as many tokens.) A training process keeps about one core busy (half of it
in the driver, waiting on the card).

**The scheduler's own estimates are not predictions.** `sbatch --test-only` said a four-card job
would start in 6.5 hours and a one-card job in two days; the opposite happened. `squeue --start`
for one job moved between 5 PM, 2 AM and 5 AM during one afternoon; the job started at 3:42 PM.

**What follows.**

- Do CPU-heavy work (tokenizing, preprocessing) only as far as needed, and know that it pushes
  every later job back, possibly over a cliff (above). Do it somewhere else if there is a
  somewhere else.
- Ask for as few cores per card as the job runs well on. A training process with memory-mapped
  data ran exactly as fast on 2 cores as on 4 (41,900 against 42,000 tokens per second); 1 core
  is being tried (4 Dec).
- Anything that must start soon goes in as one-card jobs with a limit of an hour or less. When
  nothing of yours starts, read what did start, by priority and time limit, before waiting longer:
  `sacct -a -r gpu -S <date> -X -n -P -o User,ReqTRES,Timelimit,Priority,Submit,Start,State`.
- A long run should be able to live on short jobs: checkpoint, stop cleanly before the limit,
  resume in the next job, and let a longer job take over when one starts. `slurm/pretrain_chain.sbatch`
  with `slurm/aces/queue_run.sh` does this (section 9).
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
- `sbatch --test-only` is still the way to ask whether the scheduler accepts a request without
  submitting it (its start estimate is worth nothing, see section 5). The site refuses a request
  that names neither `--nodes` nor `--ntasks` ("either --ntasks, or --ntasks-per-node, or --nodes
  should be provided"), and an H100 request without `-p gpu` gets "Requested node configuration
  is not available" (the default partition is `cpu`). Both read like an answer to the question
  and are not: run the same request once without the thing being tested.
- `--exclude` takes nodes of any partition, and one name that is no node fails the whole
  submission ("Invalid node name specified").
- Slurm keeps a copy of the script that was submitted, but whatever that script `exec`s or
  sources is read when the job **starts**. With thin header scripts that `exec` the real one, a
  `git pull` changes what every waiting job will run. That is handy and dangerous.
- A user may lower a waiting job's priority (`scontrol update JobId=<id> Nice=300`, also per
  array task as `<array>_<i>`), lower its core count (`NumCPUs=8`), and pull its begin time in
  (`StartTime=now`); all three were done here. Raising a time limit or lowering `Nice` is not
  allowed (standard Slurm; not tried). `Nice` is how to order your own jobs when they will not
  all start together.
- `--begin=now+6hours` parks a job; it is not in line until then.
- `--dependency=singleton` runs one job of a given name at a time, and here it also makes a job
  wait for earlier jobs of that name that are still in the queue, not only for running ones (four
  jobs of one name submitted together: the first was eligible, the other three showed
  `Dependency`). A job that must be able to start while its predecessor runs cannot use it.
- A finished job answers `squeue -j <id>` with "Invalid job id specified" about a minute after
  it ends; a controller hiccup answers with "Socket timed out". Do not read the second as the first.
- A job's environment has `SLURM_JOB_START_TIME` and `SLURM_JOB_END_TIME` (Unix time; Slurm
  25.11), so a script knows its own deadline without asking the scheduler.
- `--signal=B:USR1@900` sends USR1 to the batch shell 15 minutes before the limit. The shell must
  be the script itself (`exec bash real_script`), and `wait` returns early when the trap fires,
  so loop on it.
- Job output goes where `--output` says, relative to the folder `sbatch` was run from. That
  folder has to exist (standard Slurm; here `logs/` was always made first).
- Nodes carry features that `sinfo` does not show unless asked: `sinfo -p pvc -N -o "%N %G %f"`
  (on the Intel nodes `xelink4`, `xelink2`, `no_xelink`, `gen4_fabric`, `gen5_fabric`; section
  11). `--constraint=<feature>` asks for one, and `scontrol show node <name>` lists a node's
  features and which partitions share it (the two-card and four-card Intel nodes are in `cpu`
  too, so CPU jobs can hold every core of a node whose cards are all free).
- There is nothing to run a command on a schedule: `scrontab` answers "scrontab is disabled on
  this cluster". Whatever has to happen regularly belongs in a job that is running anyway. The
  case here was keeping weight snapshots before the run prunes them: it went into the trainer
  (`weights_archive`), after one evening of a laptop doing it over ssh.
- Shares in the queue are equal per account (`sshare`: `RawShares` 1 for each of about 900
  accounts), so a larger balance of units does not buy priority.
- `scontrol show res` lists reservations, among them maintenance windows: a job whose time limit
  reaches into one does not start before it. On 4 Dec there was none, only two Intel nodes
  reserved for another project.

## 7. Measured performance

One H100 PCIe, PyTorch 2.15, bf16, `torch.compile`, sequence length 2,048:

| Model | Micro-batch | Tokens per second | Peak GPU memory |
|---|---|---|---|
| 1.09B parameters (2048 wide, 22 layers) | 8 | 42,000 | 48 GB |
| same | 16 | does not fit (out of memory at 79 GB) | |
| 176M parameters (768 wide, 22 layers) | 16 | 152,000 (133,000 to 159,000 between cards and nodes) | not measured |

- GPU utilization 100% in both core settings, so the card is the limit, not the data path.
- Four H100s with DDP: **not measured yet** (no four-card H100 job had started by 4 Dec).
- The Intel cards, one to eight with DDP, are in section 11: 12,900 tokens per second on one,
  66,000 on eight.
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
| For two days every job we had queued asked for 8 to 48 hours, and none started, while 143 jobs of an hour or less from accounts at or below our priority did. The records that show this were there on the first day. | two days of training | When nothing starts, look at what did start. Queue the shortest job that can make progress next to the long ones. |
| The 96-core data build (1,223 core-hours) put the account 250 core-hours over a cliff in the fair-share order that nobody had looked for. It kept 7 of its 96 cores busy. | a week or more at a quarter of the fair share | Before any CPU job, list the accounts by use and find where the next big one sits (section 5). Size a job from a short trial (`sacct -o TotalCPU,CPUTimeRAW`), not from what the node has. |
| For three days the plan was "wait for an H100". The same cluster had a hundred idle GPUs of another make, listed by `sinfo` the whole time. | three days of training | When the wanted hardware does not come, list everything the cluster has (`sinfo -o "%P %G %D %t"`) and measure the model on it for ten minutes. |
| A speed test of several cards had an evaluation inside its timing window, and its job script piped the trainer through `grep`, which held the output back. | an hour of wrong numbers | A speed test logs a row per step, evaluates outside the rows that count, and is read from the metrics file. |
| Eight Intel cards were first tried with eight cores and ran at half speed; with a single test it would have read as "eight cards do not scale". | none (caught) | Vary one thing at a time: cores first, then library settings, then the model's own knobs. |
| The rule "the run goes to the job that can give it the most GPU-time" let a slower job with a long limit take the run from a faster one near the faster one's end. With one kind of card that never mattered; with two kinds of unequal speed it would have cost hours at half speed every two days. | none (found by working the rule through by hand before it could happen) | When a rule gets a new kind of input, replay its cases with the new numbers. A rule about hand-overs needs speed in it, not only capacity. |
| On one node the first card hung on every operation. The trainer sat in its first exchange between cards at 100% CPU and logged nothing; the check that runs before a take-over had no time limit and would have hung as well. | 40 minutes of a four-card test | Every check of a device has a time limit of its own (`scripts/gpu_preflight.py --timeout`), and names the device it was waiting for. |
| A cost table said eight Intel cards cost 780 SU per billion tokens. The figure multiplied the one-card speed by eight and was written before eight cards were measured. The real figure is 1,290. | a wrong answer to the project's owner, corrected the next day | A number computed from a model of the system is labelled as such until the measurement exists, and replaced when it does. |
| To speed up the exchange between cards, a oneCCL setting that makes the cards read each other's memory was tried on a shared node (`CCL_SYCL_FORCE_PCIE=1`). One card was lost and stayed lost, for everyone. | one GPU of a shared node out of service, and a report to the help desk | On shared hardware, try only what the vendor documents for that hardware. A "force" switch found in a library's source is not that. |
| The check before training passed a node that showed seven of its eight cards. | none (found by hand the same hour) | A check counts what it expects. Testing only what it can see is not enough. |
| A faster setting for the exchange between cards went into the run's config on the strength of three sampled values per card and "the same loss at step 6". At step 6 the learning rate is a few millionths: that loss would have come out the same with half the gradient missing. A test on two nodes then got a wrong value from an exchange of the same size. | none (switched off before any job used it; proven value for value the same afternoon) | Before trusting a check, ask what it would have shown had the thing been broken. Then break the thing on purpose and look. |
| The node with the lost card was added to the waiting jobs with `scontrol update ... ExcNodeList`. Two of them started that afternoon, saw the run in better hands and queued themselves again from their own environment, which did not have it. | none (seen 45 minutes later, before a job landed there) | A setting that must outlive a job goes in the file every job reads at its start (`slurm/env.sh`). What is written into one job dies with that job. After changing a waiting job, look at the next job it queues. |
| Every test on four Intel cards had landed on the same node, and the notes said "the four-card nodes exchange directly". The cluster has four-card nodes with linked cards and four-card nodes without, named in each node's Slurm features, which nobody had read. A two-node test asked for "two four-card nodes", got one of each, and its process group died while forming. A faster exchange setting had by then been proven on three nodes and switched on for every kind. | one two-node test; the next one had to wait for two matching nodes to be free | Read what the scheduler knows about a node (`sinfo -o "%N %G %f"`) before calling two nodes the same, and write the node's name beside every measurement. What must be right on every node is checked by every job on its own node. |
| The scratch folder reached its limit on the number of files (not bytes: 3% of the space was used). The Intel compile cache had grown to 93,000 files over two days of tests, and nobody had looked at the second column of `showquota`. The first job that needed new kernels, a chat fine-tuning rehearsal whose settings asked for the autotuned compile, failed at its first step on both of its attempts, and the long run's next job would have started from a cache that could not take one more file. | two rehearsal jobs (about 180 SU); found 25 hours before the long run's next start | Look at file counts as well as bytes (`showquota`). Caches that grow go where the file limit is high, and tests get a cache of their own. A fine-tuning run compiles the way its pretraining config says (`compile_modes`), so the autotuned mode is not tried on hardware it was never meant for. |
| A link asked whether a node of its size exists with `echo "$nodes" \| grep -q ...` in a script under `set -o pipefail`. `grep -q` leaves at its first match; bash writes the list a line at a time, the next line met a closed pipe, the `echo` died of it, and pipefail turned a found node into "no node with exactly 4 Intel cards is listed". The link trained, and queued no successor. On the Mac it had failed a test about 3 runs in 100; on the cluster it showed once (6 Dec, the first job of a side run, whose size matches the first line of the list, so 29 lines were still to be written). | none: the job's log said "queue one by hand" and one was queued 11 minutes later | Under pipefail, never take a yes or no from `... \| grep -q`: count with `grep -c`, or give grep the text without a pipe. A test that fails once and passes on the rerun is a finding, not noise. |

## 9. What can be copied from this repository

| File | What it gives a new project |
|---|---|
| `slurm/aces/*.sbatch` | thin header scripts with the ACES resource lines; each `exec`s a generic script |
| `slurm/aces/env.example.sh` | modules, proxy, environment, caches on scratch, the shared compile cache |
| `slurm/pretrain_chain.sbatch` | a resumable training job: clean stop before the time limit, one trainer per run folder (lock), the run goes to the job that can train it for longer without ever going to a slower one early (speed times time left: a two-day job takes over from a one-hour job of no more speed, a four-card job from a one-card job, and a slower job stays for a faster one's own end instead of asking), cards of unequal kinds counted by a worth per card, a check of the cards before any training start, a trial run before a take-over, a watchdog, a `HOLD` file, and links that queue their own successors |
| `slurm/aces/queue_run.sh` | queue links of several sizes and lengths (`1@0:55:00 1 2 4`) with 2 cores per card, each kind under its own job name; refuses to queue a run with no stopping point |
| `scripts/gpu_preflight.py` | one line per card (NVIDIA or Intel): free memory and a small computation, exit 1 at the first card that fails, after two minutes without an answer, or when fewer cards are visible than the job was given |
| `scripts/exchange_bench.py`, `scripts/host_copy_bench.py` | Intel cards: what the exchange of a gradient costs by itself, and how fast a buffer moves between a card and host memory with one card and with all of them copying |
| `scripts/exchange_check.py`, `settle_bucket_setting` in `train/dist.py` | is the exchange between the cards exact: every value of a test buffer the size of the gradient, compared on every process; by hand on any node, and by the trainer itself at the start of every job that wants the gradient to travel as one piece |
| `weights_archive: true` (`train/checkpoint.py`, `archive_weights`) | a long run keeps every weights-only snapshot: each gets a second name (a hard link) in `runs/<run>_archive/checkpoints/` the moment one is written and before the run prunes its older ones, so the run's folder stays small and the whole series stays; a failure only warns |
| `scripts/ddp_probe.py` | does multi-card training work on this machine: collectives of several sizes and a small DDP backward, in under a minute |
| `scripts/device_probe.py` | tokens per second and peak memory of the real model on one card of any kind, without data or optimizer |
| `configs/ultra_pvc.yaml`, `slurm/aces/queue_run.sh --pvc` | the same run on the Intel cards: half the micro-batch, twice the accumulation, links kept on whole nodes |
| `slurm/proxy_ab.sbatch` | an array of short one-card experiments with the same watchdog and a time limit on scoring |
| `slurm/data_build.sbatch` | a resumable CPU build that two copies can never run at once |
| `scripts/test_slurm_chain.sh`, `scripts/test_slurm_proxy.sh`, `scripts/test_slurm_data.sh` | how to test job scripts without a cluster: stand-ins for the trainer, `python`, `squeue`, `sbatch`, `sinfo` and `scontrol` |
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
- For small models the Intel cards (section 11) are the obvious first choice: 48 GB, a third of
  an H100 each, and a one-card job starts within a minute instead of within hours. Use one card
  per experiment; nothing in section 11 about several cards applies then.
- Several Intel cards in one job pay for every optimizer step with an exchange through host
  memory: about one second per GB of gradient on eight cards (section 11). A small model has a
  small gradient, but it also has short steps, so measure before believing a card count.
- For a job of several cards the nodes with linked cards are the ones to want
  (`--constraint=xelink4` or `xelink2`): their cards exchange a 4 GB buffer in under a tenth of
  a second, cards without a link need almost five on eight cards (section 11, "The nodes are of
  three kinds"). The number of cards on a node does not tell the kind; `sinfo -o "%N %G %f"` does.
- A setting whose failure would be silent (a faster exchange, a different transport) is proven
  by every job on the cards it was given, at its start, and not once by hand on the nodes a test
  happened to land on (section 11, "Every job now proves the exchange").
- Keep an array off the nodes with a known bad card (`--exclude=ac089,ac024,ac068` on 4 Dec 2026;
  section 11 says how each was found). A faulty node is idle more often than the others, so
  short jobs are sent to it first, and a check of the card at the start of every job
  (`scripts/gpu_preflight.py`, two seconds) turns a hung or missing card into a clean failure.

## 11. The Intel GPU nodes (the `pvc` partition)

Found on 3 Dec 2026, after three days without an H100, and in use for the real run from 4 Dec.
Everything here was measured on those two days unless it says otherwise.

**What there is.** About a hundred Intel Data Center GPU Max 1100 cards (48 GB each) on nodes
with 2, 4, 6 or 8 of them; every node has 96 real cores (two sockets of 48, no hyperthreading)
and 515 GB. Ask with `-p pvc --gres=gpu:pvc:N`. One user may hold 20 of these cards at a time
(a job over that waits with the reason `QOSMaxGRESPerUser`), tests included.

| Cards per node | Nodes on 4 Dec |
|---|---|
| 8 | ac024, ac028, ac032, ac068 (on the evening of 4 Dec only ac028 and ac032 had all eight cards usable: "A card can be gone", below) |
| 6 | ac079 |
| 4 | ac012, ac013, ac025, ac034, ac039, ac078, ac081, ac085, ac089, ac099, ac101, ac102 (ac010 drained, ac011 reserved) |
| 2 | ac082, ac083, ac086, ac087, ac094, ac095, ac097, ac100 (ac103 reserved) |

**The nodes are of three kinds, and the count of cards does not say which.** On some nodes the
cards are linked to each other (Intel's Xe Link), on others they are not, and Slurm says so in
each node's features: `sinfo -p pvc -N -o "%N %G %f" | sort -u`.

| Feature | What it means | Nodes on 4 Dec |
|---|---|---|
| `gen5_fabric,xelink4` | four cards, linked to each other | ac081, ac085, ac099 (and ac089, whose first card hangs) |
| `gen5_fabric,xelink2` | two cards, linked | ac082, ac086, ac087, ac094, ac095, ac097, ac100 (ac103 reserved) |
| `gen5_fabric,no_xelink` | no link between the cards | eight cards: ac028, ac032; four: ac034, ac039, ac101, ac102; two: ac083 |
| `gen4_fabric` (nothing about a link) | not known | eight: ac024, ac068; six: ac079; four: ac012, ac013, ac025, ac078 (ac010, ac011) |

- Linked cards exchange a 4.2 GB buffer in under a tenth of a second. Cards without a link send
  it through host memory: 4.6 seconds on eight cards ("The gradient exchange, by itself", below).
  That, and not the number eight, is why eight cards give 64% of eight times one card.
- Ask for a kind with `--constraint=xelink4` (or `xelink2`, `no_xelink`). There are three usable
  nodes of four linked cards on the whole cluster.
- Every speed in the table below was measured on one kind and holds for that kind: four cards on
  ac081 (linked), two on ac087 (linked), eight on ac028 and ac032 (not linked). Four cards
  without a link went through the trainer on the evening of 4 Dec (ac039: the line under the
  speed table); no `gen4_fabric` node has yet. For two
  days these notes said "the four-card nodes exchange directly", from tests that had all landed
  on ac081. The next test landed on ac039 and failed ("Two nodes", below).
- A process group cannot mix the kinds. oneCCL collects the link ports of every card when the
  group forms, and a group in which one node has ports and another has none dies there, on every
  process: `topo_manager.cpp:1202 get_fabric_ports: condition !host_port_ids.empty() failed`,
  then `RuntimeError: xccl: onecclCommInitRank failed with code 11`. Two nodes that both have
  ports formed a group (ac081 and ac085). Nodes that all have none should form one too: that is
  read from oneCCL's source (`get_fabric_ports` in `src/topology/topo_manager.cpp` returns
  early when no process has a port) and has not been tried.

**Software.** A second virtual environment with PyTorch's build for Intel GPUs, made after the
same `module load`: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu`.
It brings Intel's runtime (SYCL, oneCCL 2022.1, Intel MPI) as wheels, so there is no module to
load. The device is `"xpu"`, `torch.xpu` mirrors `torch.cuda` for the calls a trainer needs, bf16
autocast and `torch.compile` work (mode `default`: 13,300 tokens per second against 7,200
without), and the card computes in float64. A job gets `ZE_AFFINITY_MASK` and
`SLURM_GPUS_ON_NODE`, and no `CUDA_VISIBLE_DEVICES`. `slurm/aces/env.example.sh` picks the
environment, the compile cache and the pre-flight check by the job's partition.

**Speed of the 1.09B model** (micro-batch 4 x 2,048 tokens, 26 GB of the 48; micro-batch 8 runs
out of memory), through the real trainer, tokens per second:

| Cards | Cores | Tokens per second | Of one card each | Against one H100 (42,000) |
|---|---|---|---|---|
| 1 | 1, 2 or 4 | 12,900 | 100% | 0.31 |
| 2 | 2 or 4 | 23,350 | 90% | 0.56 |
| 4 | 4 or 16 | 45,200 | 88% | 1.08 |
| 8 | 16 or 32 | 65,000 to 67,000 | 64% | 1.6 |
| 8 | 8 | 36,000 | 35% | 0.86 |

- One core per card is enough up to four cards. Eight processes need sixteen cores: each has a
  thread that feeds its card and a oneCCL worker thread, and with one core per process the two
  take turns.
- Forward and backward alone (no optimizer, no data) is 13,300 on one card, so the trainer's own
  work costs 3%.
- The four-card row is four LINKED cards (ac081). Four cards without a link (ac039, 8 cores, six
  steps per setting, 4 Dec 20:32 CST) gave 37,300 to 42,100 with the gradient in one piece
  (37,300 to 37,900 in the last three steps) and 33,700 to 39,400 with 25 MB pieces (35,400 to
  36,600 in the last three): 73% and 69% of four times one card, where the linked four give 88%.
  The exchange is the difference: 3.5 to 6.6 seconds a step there, under a tenth of a second
  with the link.
- Four cards of an older node (ac012, `gen4_fabric`, 8 cores, six steps per setting, 5 Dec):
  42,100 to 42,500 with one piece, 39,000 to 39,600 with 25 MB pieces. The trainer's own check
  of the exchange took 8.8 seconds there (the exchange 4.4).
- Chat fine-tuning (`scripts/sft.py`; a step is 32 windows, 65,536 tokens; with the mask that
  keeps packed conversations apart a 48 GB card holds 2 windows a micro-step, 4 ran out of
  memory): 7,400 to 7,600 tokens per second on one card, 20,400 on four linked cards (ac085)
  and 8,300 to 8,600 on four cards without a link (ac039), all on 5 Dec. Two epochs of the chat
  data are 8,903 steps: about 22 hours on one card, about 8 on four linked ones, and 19 on four
  without a link, which is three cards wasted. A step this small pays for the exchange sixteen
  times as often per token as pretraining does, so this is work for linked cards or for one
  card.
- Where a step goes on eight cards (16.4 seconds; one time line per process and step, 4 Dec): 16
  micro-steps of 0.69 seconds, 4.6 seconds for the exchange of the gradient, 0.7 for the
  optimizer and 0.02 for clipping. The exchange is the part that does not shrink with more
  cards. It grows (the table after this list).
- With one DDP bucket for the whole gradient (`ddp_bucket_mb: whole` in the config) a micro-step
  takes 0.63 seconds and the step 15.4: 68,100 tokens per second against 63,900, measured twice.
  PyTorch's 25 MB buckets and every size up to 1,000 MB are the slow case. Not measured on two or
  four cards. The setting was put into `configs/ultra_pvc.yaml` on 4 Dec, taken out again the
  same afternoon before any link had used it, and put back half an hour later with a real proof.
  What had vouched for the exchange of one 4.2 GB piece was three sampled values per card and
  "the same loss at step 6". At step 6 the learning rate is a few millionths, so that loss would
  have been the same with half the gradient missing. "Two nodes" below is what made this worth a
  second look, and "Is the exchange exact?" is the proof.
- What did not change the speed: `CCL_YIELD`, `CCL_SPIN_COUNT`, `CCL_WORKER_OFFLOAD` and more
  cores than the table says.
- An evaluation (655,360 tokens in fp32 on the first card) takes about a minute and a half, and
  the benchmark pass (5,000 multiple-choice items, bf16, uncompiled) 98 seconds. Both run on the
  first card while the others wait, and both are far inside the 45 minutes of silence after
  which a job's watchdog stops its trainer. Time such a pass on one spare card before the run
  gets there: it is a two-minute job.
- A checkpoint of this model is 9.15 GB and is written and read back on one, two, four and eight
  cards; a run started on four cards and a run started on eight log the same loss to five digits.
- A cold compile (an empty cache, mode `default`) costs about 170 seconds at the first step on
  four cards: 199 seconds for that step against 28 for the next (5 Dec).
- A side run from a checkpoint of the long run works on these cards (rehearsed 5 Dec from the 5B
  milestone on four cards without a link): `scripts/branch_run.py` took 33 seconds to check the
  schedule, record the source's hash, mark it read-only and copy it; the side run resumed at the
  milestone's step, its learning rate fell from the next step on, the decay-phase data came in
  as configured, and its loss at the second step equalled the long run's own at that step to
  four digits (2.5355 and 2.5356). `--verify-only` then found the source unchanged.

**The gradient exchange, by itself, on nodes without a link between the cards** (an all-reduce
of 1,093.4M float32 values, 4.2 GB, on buffers that stay allocated; `scripts/exchange_bench.py`,
4 Dec, on two eight-card nodes: ac032, which is `no_xelink`, and ac024, which is `gen4_fabric`;
the rows for two and four cards are two and four of ac024's eight):

| Cards | One 4.2 GB buffer | 167 buffers of 25 MB |
|---|---|---|
| 2 | 2.5 s | 2.0 s |
| 4 | 4.3 s | 3.8 s |
| 8 | 4.6 s on ac032, 5.9 s on ac024 | 4.5 s, 5.9 s |

- The cards of these nodes have no link to each other (`no_xelink` and `gen4_fabric` in the
  table of kinds above). oneCCL says so when it starts ("topology
  recognition shows PCIe connection between devices"; at debug level "no connection between
  vertices") and falls back to the host: it copies every card's buffer to host memory, runs a
  ring all-reduce between the processes over its own transport (libfabric, provider `tcp`) and
  copies the sum back. On a node with linked cards the same exchange takes 0.085 seconds
  ("Two nodes", below).
- All eight cards of a node hang off one PCIe uplink: `readlink -f
  /sys/class/drm/card<N>/device` shows the same chain of bridges for every card. A 4.2 GB copy
  from one card to host memory takes 0.10 seconds alone and 0.8 when all eight copy at once;
  back to the card it is 0.24 alone and 1.2 to 1.9 with eight (`scripts/host_copy_bench.py`).
  So about half of the exchange is the two copies, and no setting can touch that half.
- Host-side settings that made no difference (within 5%): `CCL_ATL_SHM=1`,
  `CCL_STAGING_BUFFER=usm` or `regular`, `CCL_ALLREDUCE=rabenseifner`, `nreduce` or `2d`.
  Worse: `recursive_doubling` (7.9 s), two oneCCL workers per process with 25 MB buffers (17 s),
  `CCL_ATL_SHM=1` together with two workers. `FI_PROVIDER=shm` is refused. A little better, for
  one large buffer only: `double_tree` and two workers per process (4.1 s).
- An exchange written for this layout (every process copies its gradient into shared host
  memory, sums an eighth of all eight, and copies the sum back) should take about 2.7 seconds:
  0.8 up, 0.3 to sum, 1.5 down. That would be 13% more tokens per second. Not built.
- The library's own list of settings is the place to look: `CCL_LOG_LEVEL=info` prints every
  setting with its value when a process starts, `CCL_LOG_LEVEL=debug` names the algorithm each
  collective took, and `strings` on `libccl.so.1` in the environment's `lib/` lists all 313
  names. The source is public (`src/common/env/` in the oneCCL repository).
- **Do not make the cards read each other's memory.** `CCL_SYCL_FORCE_PCIE=1` switches oneCCL
  to the code it has for consumer cards. The 4.2 GB exchange then took 0.37 seconds, three
  times, with the right values at the three places checked. Seconds later, at the next
  allocation, one card answered `UR_RESULT_ERROR_DEVICE_LOST` and stayed gone ("A card can be
  gone", below). The setting is not meant for these cards, and a shared node is no place to
  find out which others are not.

**Two nodes (4 Dec, 14:48 CST, four minutes on two whole four-card nodes with linked cards,
ac081 and ac085; first look, being followed up).** A process group of eight across two nodes
forms at once (`xccl`, one
`torch.distributed.run` per node with the same rendezvous address). Each node has Ethernet and
200 Gb InfiniBand (`ib0`, `mlx5_0`). All-reduces on card buffers, values read at both ends:

| Where | Transport | 25 MB | 4,400 MB |
|---|---|---|---|
| one four-card node (ac081, linked cards) | (inside the node) | 0.001 s | 0.085 s, right at both ends |
| two nodes, 8 processes | oneCCL's own choice, which is `tcp` | 0.23 s | **wrong at the far end**: 34 where 36 was due, on every process |
| two nodes | `FI_PROVIDER=tcp` | 0.23 s | wrong the same way |
| two nodes | `FI_PROVIDER=psm3` | 0.004 s | wrong at the far end: 35 where 36 was due |
| two nodes | `FI_PROVIDER=verbs;ofi_rxm` | no group: `fi_getinfo` error -61 | |

The second look (17:30 CST, job 2466227) measured nothing. Asked for "two four-card nodes", it
was given ac039 and ac085: one without a link between its cards and one with. The group died
while forming, on all eight processes and with both transports tried (`get_fabric_ports`, in
"The nodes are of three kinds" above); the whole job, six steps, was over in 2 minutes 42
seconds. The cards of both nodes passed their check afterwards. The third look asks for the
kind by name (`--constraint=xelink4`, and a second job with `--constraint=xelink2`), and there
the cluster is small: three usable nodes of four linked cards, which the `cpu` partition's jobs
fill as well (that evening one was full of one-card jobs, one of them with two days to run, and
CPU jobs held every core of the other two).

What this does and does not say. (1) On a node whose cards are linked the whole gradient is
exchanged in under a tenth of a second where the eight-card nodes, which have no link, take 4.6.
The trainer's own numbers agree (four linked cards give 88% of four times one card;
with a 3.8-second exchange they could not). (2) Across nodes the default transport is useless
(167 pieces of 25 MB would take 38 seconds a step) and `psm3` looks fast (0.7 seconds a step).
(3) A single piece above 4 GiB came back wrong across nodes. oneCCL prints
`CCL_SYCL_ALLREDUCE_SCALEOUT_THRESHOLD: 4294967296` among its settings, so something changes at
that size. Not yet known: whether the wrong value stays wrong or was read before the library
had finished (the probe did not wait for the card before reading), whether 25 MB pieces are
right over their whole length across nodes, and how fast the trainer is on two nodes. The
trainer was not run: the job script started it only for a transport that passed the probe.

**The third look answered those (5 Dec, 03:59 CST, job 2467115: two nodes of two linked cards,
ac087 and ac097, four processes, 28 minutes).** oneCCL sees the pair as one system with its
link ports healthy (`single_node: 0`, `host_rank_counts: 2 2`, `p2p_access: 1`). Every value
compared on every process, three readings each (`scripts/exchange_check.py`); the control,
one buffer damaged on purpose, was reported by all four:

| Across the two nodes (`psm3`) | Result |
|---|---|
| the gradient as 167 pieces of 25 MB | every value right, 3 passes |
| the gradient as 9 pieces of 512 MB | every value right, 2 passes |
| one piece of 1,024 MB, of 2,048 MB (a little under and a little over), of 4,096 MB less 1,024 values | every value right |
| one piece of 4,096 MB plus 1,024 values | **wrong: 939 million of 1,074 million values** |
| the gradient as one piece (4,171 MB) | **wrong: 826 to 899 million of 1,093 million values**, 3 passes, and the same at all three readings |
| the gradient as 25 MB pieces over `tcp` | right, and one piece wrong there as well |

So the line is at 4 GiB exactly, the wrong values stay wrong (it is not a reading taken too
early), and anything under the line is right. The first look had seen only the far end of the
buffer and called it "wrong at the far end": most of it is wrong.

The trainer itself, eight steps each, one time line per process and step:

| Layout | A step | Tokens per second |
|---|---|---|
| one node, 2 linked cards (25 MB pieces) | 63 micro-steps 43.5 s, exchange 0.8 to 1.7 s, optimizer 0.7 s | 23,300 |
| two nodes, 2 + 2 cards, 25 MB pieces | 31 micro-steps 21.0 s, **exchange 18.4 to 26.6 s**, optimizer 0.7 s | 25,500 |
| two nodes, 2 + 2 cards, 512 MB pieces | 31 micro-steps 20.1 s, **exchange 1.5 to 1.9 s**, optimizer 0.7 s | 46,600 |

- Four cards on two nodes give exactly twice two cards on one node, if the pieces are large.
  With PyTorch's 25 MB pieces the exchange costs as much as all the computing and the second
  node buys nothing. (By itself the same exchange of 167 pieces took 1.4 to 1.9 seconds; inside
  DDP, where each piece goes out as the backward pass reaches it, it took ten times that.)
- The micro-steps are a little faster with large pieces as well (0.65 seconds against 0.68),
  as on one node.
- The rule for a group that spans nodes: pieces well under 4 GiB and far above 25 MB; 512 MB is
  measured. `ddp_bucket_mb: whole` stays refused there, since the whole gradient is 4,171 MB.
- By the same arithmetic two nodes of four linked cards would take about 12.5 to 13 seconds a
  step (16 micro-steps of 0.65 s, an exchange of 1.5 to 2 s, the optimizer), about 81,000 to
  84,000 tokens per second against 68,100 for eight cards on a node without links. Measured on
  6 Dec: 87,400 (the block after this list).
- Both runs on two nodes finished their steps and wrote their checkpoints, and then ended with
  exit code 1: the launcher on the second node (`torch.distributed.run`) fails as the first
  one closes the rendezvous. A job script that ran this for real would have to judge by the
  checkpoint and not by the exit code, or start the workers without that launcher. (6 Dec: the
  processes themselves crash while shutting down, on every node. The block below has the cause
  that could be found and the way out.)
- The cards of both nodes passed their check afterwards.

**Two nodes of four linked cards, through the run's own job chain (6 Dec, 10:15 to 11:37 CST,
ac081 + ac085).** A link of the run can span nodes now: `slurm/aces/queue_run.sh --pvc 8n2` asks for
it, `slurm/node_launch.sh` starts each node's processes of the one group, and
`configs/ultra_pvc_nodes.yaml` sends the gradient in 512 MB pieces. It was tried on a test run in a
second clone of the repository, under job names of its own, so that the long run and its queued
links were never touched.

| What | Result |
|---|---|
| Speed, 4 + 4 cards | 87,100 to 87,800 tokens per second over ninety steps (12.0 s a step), against 65,500 for eight cards on one node without links: a third more |
| The exchange, proven at every start | 9 pieces of 512 MB right in every value on all 8 processes, five starts out of five; the exchange took 0.03 to 0.07 s, the comparison 7 to 10 s |
| Loss against the long run's own first 120 steps | equal to four decimals at every logged step (5.9748 against 5.9746 at step 120), although the test run did steps 1 to 12 on one card and the rest on 4 + 4, with a hand-over and a restart in between |
| Hand-over from a one-card job | the trial of two steps passed in 96 s, the one-card job was asked, wrote its checkpoint at step 12, and the group over two nodes was training 70 s later |
| The time limit | signal at 10:58:57, checkpoint written and the job gone by 10:59:29 with exit code 0; the successor it had queued started on the same two nodes 2.5 minutes later and resumed at step 117 |
| Evaluations, the benchmark suite, snapshots, a milestone | the first process worked alone for up to 230 s while seven waited across the nodes: no timeout and no error in four evaluations, two suites, two weight snapshots with their archive names and one milestone |

- **A group over several nodes must not end by a normal exit.** In the first try (job 2481233) the
  trainer finished its two trial steps, destroyed its process group, and then every process died
  with SIGSEGV while it was shutting down. The launcher returned 1 and the chain took the trial
  for failed, which is what it is for: the working trainer was left alone. A probe job (2481279)
  narrowed it down. A group that had only exchanged one tensor ended cleanly whichever way it
  left (with or without `destroy_process_group`, by a normal exit or `os._exit`). The trainer,
  ending as it always had, died with SIGSEGV on all eight processes again, with no Python trace
  even under `PYTHONFAULTHANDLER=1`, so the crash is in the libraries' own shutdown after Python
  is done. The same two steps ended with exit code 0 when every process, after one last barrier,
  left with `os._exit(0)`. `cleanup()` in `train/dist.py` now leaves that way for an XCCL group
  that spans nodes, and for no other. Everything that must be on disk is written before it.
- The exit code of the job is the head node's (`slurm/node_launch.sh`). With the way out above,
  both nodes returned 0 in every later run.
- For the chain's arithmetic a card in such a group is worth 26 hundredths of an H100 (4 + 4)
  or 28 (2 + 2); four nodes of two are not measured and stay at the estimate of 23.
- Two runs on one account need job names of their own: a link finds the waiting links of its
  kind by name, and `--wake` wakes by name. `MAXGPT_NAME=<name>` in front of `queue_run.sh`,
  next to `MAXGPT_RUN`, gives a second run its own (a side run, a test).
- Only ac081 and ac085 are usable nodes of four linked cards. On ac099 the second card
  (0000:1c:00.0) lists and never answers (5 Dec, job 2473344: nothing after 120 s, nothing after
  60 s by itself, while the other three passed in about 3 s; reported 6 Dec), and ac089's first
  card hangs the same way. A link of 4 + 4 therefore needs both of these two nodes whole at once.
- Not tried: four nodes of two linked cards, a group over nodes for longer than half an hour,
  and chat tuning over nodes.

**A second run beside the main one, and the trainer on an older four-card node (6 Dec, from
20:00 CST).** The 20B comparison model is a copy of the main run's 15B checkpoint with a decay
of its own (`configs/ultra_pvc_demo20.yaml`), trained in its own folder while the main run goes on.

- The copy is a CPU job: `scripts/branch_run.py` took 2 min 15 s for the 9.2 GB checkpoint
  (hash, copy, hash of the copy) and leaves the source read-only with its hash beside it. The
  `cpu` partition refuses a job that names neither `--nodes` nor `--ntasks`.
- A side run needs four things of its own, all given in front of `queue_run.sh` and handed on by
  each link: job names (`MAXGPT_NAME`), the run folder (`MAXGPT_RUN`), a compile cache
  (`MAXGPT_SIDE_CACHE`, read by `slurm/env.sh`; the main cache sits in a folder near its file
  limit) and the nodes to stay off (`MAXGPT_EXCLUDE_ALSO`, also read there: a list given only as
  `MAXGPT_EXCLUDE` is replaced by the settings file at the next link).
- **`gen4_fabric` nodes of four cards run the trainer, at 86% of the speed of the newer ones.** The
  link landed on ac013 within seconds (three such nodes were idle while all four `no_xelink`
  four-card nodes were busy). The start-up proof passed (the gradient as one piece, right in
  every value on all four processes; the exchange took 7.8 s). Five readings of ten steps each:
  31,600 to 33,300 tokens per second, against 37,700 on ac039 (`no_xelink`) and 45,200 on linked
  cards. A cold compile cache cost the first steps about three minutes.
- Its first job could not queue its successor: the false "no node with exactly 4 Intel cards"
  of section 8. One was queued by hand with the job's own command and begin time
  (`MAXGPT_BEGIN=now+6hours MAXGPT_IF_NONE=1` in front of the same line). The fix reached the
  cluster's copy of the scripts 15 minutes later.

**Eight cards over two nodes WITHOUT a link train as fast as eight on one node (7 Dec, 00:35 to
00:55 CST).** A trial of 60 steps from step 0 on ac034 and ac102 (`no_xelink`, four cards each;
`MAXGPT_PVC_FEATURE=no_xelink MAXGPT_PVC_WEIGHT=21` in front of `queue_run.sh ... 8n2`, 512 MB
pieces): the start-up proof was right in every value on all 8 processes (the exchange took 4.26 s,
against at once on linked cards), the losses at steps 10 to 60 matched the main run's own first
steps to the fourth decimal (10.8892 against 10.8893, then 7.0339 on both), and four readings of
ten steps each gave 67,100 to 69,200 tokens per second (65,500 on one eight-card node, 87,100 to
87,800 on two linked nodes). So a card on such a pair is worth 20, like a card of an eight-card
node, and any two free four-card `no_xelink` nodes are one more place for an eight-card job. The
test was 19 minutes long: nothing is known yet about days on end. What the 20-card limit of one
user means for it: a run that renews itself needs 8 cards for its successor while it still holds
8, so a second eight-card job of ours blocks that successor (the scheduler then no longer plans
it onto a node, and the node it was waiting for is open to others).

**Is the exchange exact? On one node, yes, value for value** (`scripts/exchange_check.py`, 4 Dec,
15:11 to 15:21 CST). Every process fills its buffer with whole numbers that depend on the
position and on the process, the buffers are all-reduced, and every value of the result is
compared with the sum it has to be, three times: at once when the call returns, after waiting
for the card, and two seconds later.

| Node | The gradient in one piece (1,093,434,943 values, 4,171 MB) | The same as 167 pieces of 25 MB | One piece just under and over 2 GiB and 4 GiB |
|---|---|---|---|
| eight cards, no link (ac032) | every value right on all 8 processes, 3 passes; the call returns after 4.7 to 4.9 s | every value right, 3 passes; 4.6 to 5.3 s | every value right, 2 passes each |
| four linked cards (ac081) | every value right on all 4, 3 passes; the call returns at once (0.00 s) | every value right, 3 passes | every value right, 2 passes each |
| two linked cards (ac097) | every value right on both, 3 passes; the call returns at once | every value right, 3 passes | every value right, 2 passes each |
| four cards, no link (ac039, 4 Dec 20:32 CST) | every value right on all 4, 2 passes; the call returns after 3.8 to 3.9 s | every value right, 2 passes; 3.5 and 6.6 s | not run |
| four cards on an older node (ac012, `gen4_fabric`, 5 Dec 04:10 CST) | every value right on all 4, 2 passes; 4.1 to 4.4 s | every value right, 2 passes; 3.5 and 3.8 s | not run |

Not in the table: two cards without a link, and the six-card and eight-card `gen4_fabric` nodes. A link of the
run can land on any of them, so the proof is no longer left to a table.

**Every job now proves the exchange on its own cards before it uses one piece.** Where the config
says `ddp_bucket_mb: whole`, the trainer sends a test buffer as large as the gradient through
one all-reduce when it starts, compares every value on every process (the same arithmetic as
`scripts/exchange_check.py`, three readings) and lets the processes vote
(`settle_bucket_setting` in `train/dist.py`). Timed inside the trainer on four cards without a
link (ac039, 4 Dec 20:32 CST, the repository as committed, the model at full size): 10.0
seconds, 5.3 of them the exchange. The job then trained six steps with one piece and six with
25 MB pieces, and left no `EXCHANGE_WRONG`. The run's own repository on the cluster has the
check since 4 Dec 20:55 CST. Not yet run on eight real cards: with eight processes it has only
run on a laptop (a clean exchange, one handed in damaged, one damaged on a single process, and
one damaged in both sizes each reach the same verdict on all eight), so the first link on eight
cards after that date is its first real run there. If it fails to start, the link counts a
strike, queues another and wakes the links of other sizes (`carry_on` in
`slurm/pretrain_chain.sbatch`).
- Right everywhere: one line, `[train] exchange check: one piece of 1,093,434,943 values (4,171
  MB) came back right in every value on all 8 processes`, and the gradient travels as one piece.
- Wrong on any process: the same test in PyTorch's 25 MB pieces. If those are right, the setting
  is set aside for that job on every process, the job trains with 25 MB pieces, says so
  (`EXCHANGE CHECK FAILED`, and `set aside` in the line about the pieces), and leaves a file
  `EXCHANGE_WRONG` in the run folder with the node's name. If the pieces are wrong too, the job
  stops: nothing those cards exchange could be trusted.
- A group with processes on more than one node is refused the setting before any exchange.
- The tests damage a test exchange on purpose (handed in damaged by one process, and damaged on
  one process alone after the exchange) and require every process to reach the same verdict:
  `scripts/test_exchange_check.py` [5] to [11], and `scripts/test_ddp.py` [6d] for a whole
  training run that sets the setting aside and ends on the same weights.

- The check was shown to see what it is there for, on the eight-card node at full size: with one
  process's buffer corrupted on purpose in its last thousandth (values 1,092,341,509 to
  1,093,434,942, beyond the 4 GiB mark), in its middle and at its head, all eight processes
  reported the damage with exactly those positions, at all three readings.
- On a four-card node the call returns before the cards have finished, and what is read from the
  buffer right afterwards is still right: the reading waits for the exchange. So the 0.085
  seconds of the two-node test (call plus two values read) is the cost of the exchange there.
- This is the proof the one-piece setting lacked, and with it the setting went back into
  `configs/ultra_pvc.yaml` at 15:40 CST the same day. It holds for the three nodes in the table.
  Across nodes nothing is proven, and one piece of this size is known to come back wrong there:
  a group that spans nodes must not use the setting (the trainer now refuses it there).
- What did not work in getting here. The first control at full size on a four-card node proved
  nothing: its job had been sent out with an empty node list (the submit script took the list
  from `sinfo`, and `sinfo` returned nothing at that moment; `sbatch --exclude=,ac089,ac024` is
  accepted without a word), it landed on four cards of a shared eight-card node, the program
  crashed at its first line, and the job script counted the crash's exit code 1 as "the check
  saw the corruption". Two rules: a list built from a command's output is tested for being
  empty before it is used (`queue_run.sh` does; the one-off copy did not), and a control passes
  on the line that names the damage, never on an exit code a crash gives too.

**Cost.** 30.56 SU per card-hour plus `max(cores, memory / 5.08 GB)`. With what the links ask for
(32 GB plus 24 GB per card; one core per card, sixteen cores for eight cards):

| Job | SU per hour | SU per billion tokens |
|---|---|---|
| 1 card | 42 | 895 |
| 2 cards | 77 | 915 |
| 4 cards | 147 | 905 |
| 8 cards | 289 | 1,290 at the real run's 62,200 tokens per second (1,200 to 1,230 in the short tests) |
| 1 H100 (64 GB) | 141 | 930 |

Up to four cards the price per token is the H100's, without the wait, on nodes whose cards are
linked. Four cards without a link cost about 1,080 SU per billion with one piece and 1,140 with
25 MB pieces (147 SU an hour at 37,700 and 35,800 tokens per second, ac039); two cards without
a link have not been measured. Eight cards cost
about 40% more per token, because each of the eight gives 64% of what it gives alone on nodes
that have no link: the eight-card job buys speed, not economy. (These notes first said 780 SU per billion for eight cards. That figure
took eight cards for eight times one card and was written before the eight-card speed was
measured.)

**In use.** The real run started on one of these cards on 4 Dec at 00:21 CST and was handed to
eight at 01:06 by the links themselves: the eight-card link checked its cards, trained two steps
in a folder of its own, asked the one-card link to stop, and resumed from that link's checkpoint
75 seconds after asking. It then trained at 63,000 to 64,000 tokens per second.

**The queue** (the night of 3 to 4 Dec, from `sacct`). Six one-card jobs started within 25
seconds each, eight two-card jobs within a minute. A job of several cards has to hold a whole
node (next paragraph): eleven four-card jobs started within 30 seconds, three more submitted
together after midnight waited 24 to 38 minutes, and three eight-card jobs waited 1, 7 and 53
minutes. Other people's one-card jobs are spread over the nodes (one user ran 20 of them at a
time), and CPU jobs fill the cores of some.

By day (Friday 4 Dec, 11:20 to 12:10 CST) five eight-card jobs in a row started within seconds:
the eight-card nodes are in no other partition, so only Intel-GPU jobs can sit on them. Then
another user's one-card jobs with eight-hour limits landed on the last free one, and the next
eight-card job was told eight hours. Whole four-card nodes were scarce all day: they are in the
`cpu` partition as well, so CPU jobs fill their cores, and one-card jobs sit on the rest (a job
asking for two whole ones was estimated at three hours, then at nine). A run that needs a whole
node keeps its place only while it holds the node: do not stop a working eight-card job to
change a setting unless another whole node is free at that moment. And one user may hold 20
Intel cards at a time, tests included: beside an eight-card run there is room for one more
eight-card job, not two.

**What it took to train on several cards** (`train/dist.py`, `cfg.py`, `slurm/aces/queue_run.sh`):

1. The backend is `xccl` (`init_process_group(backend="xccl")`), one process per card, each
   calling `torch.xpu.set_device(local_rank)`.
2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` must not be in the environment. With it
   the first collective of a process that holds a large model segfaults ("invalid permissions for
   mapped object"). Small test programs do not show it. This took the longest to find.
3. oneCCL starts one worker thread per process and pins it to a core of its own choosing, which
   a job confined to a few cores does not own: `pthread_create returns 22`. Set
   `CCL_WORKER_COUNT=1` and `CCL_WORKER_AFFINITY` to a list with one of the job's cores per
   process (a single number is refused: "expected at least 2 values").
4. A job must hold **every** Intel card of its node. oneCCL opens all of the node's cards when
   it starts and stops when one belongs to another job (`ze_fd_manager ... open failed`). None
   of `CCL_ZE_IPC_EXCHANGE=sockets|pidfd|none`, `CCL_ZE_ENABLE=0`, `CCL_TOPO_FDINFO=0` or
   `CCL_ATL_HMEM=0` changes that. So a job of N cards is kept on nodes that have exactly N
   (`--exclude` all the others; `queue_run.sh --pvc` builds the list from `sinfo`). A one-card
   job has no such limit.
5. DDP is started with `init_sync=False` and the trainer compares a fingerprint of the weights
   across the processes itself. This was added while hunting item 2 and has not been tried
   without since.
6. Sixteen cores for eight cards (the table above).

**A card can hang.** On 4 Dec the first card of ac089 answered nothing: a 2,048 x 2,048 matrix
product on it never returned, for any process, while the node's other three cards took 0.4
seconds. A trainer on that node sat in its first collective at 100% CPU and wrote no line.
What showed it: `py-spy dump --native --pid <pid>` (a `pip install --target` of py-spy takes a
minute and works on the compute nodes) ended in `urEventWait`, and
`ZE_AFFINITY_MASK=<card> python scripts/gpu_preflight.py` run once per card found the one.
`gpu_preflight.py` now fails after two minutes without an answer and names the card, and
`MAXGPT_EXCLUDE=<node>` keeps the links of a run off a node.

**A card can be gone.** After the device was lost on ac024 (above), every later job on that
node saw seven cards: `torch.xpu.device_count()` said 7, `ZE_AFFINITY_MASK=4` showed no card at
all, and the kernel still listed all eight with the `i915` driver. Slurm went on offering the
node as eight cards. The seven were healthy, so the check before training passed ("7 card(s)
ready", exit code 0), and a job of eight processes would have died at its eighth.
`gpu_preflight.py` now counts: fewer cards visible than the job was given (its own
`ZE_AFFINITY_MASK` or `CUDA_VISIBLE_DEVICES`, else `SLURM_GPUS_ON_NODE`) fails the check, and
`--expect` overrides the count. The card did not come back by itself. The node needs the
site's staff, so tell them, and keep the run's links off the node until they have
(`MAXGPT_EXCLUDE`, and `scontrol update JobId=<id> ExcNodeList=...` for jobs already queued).
The stray control job above found a second one the same afternoon, on ac068: a job given six of
its eight cards could reach five, and with `ZE_AFFINITY_MASK=0` no device was listed (the kernel
showed all eight). That card had been usable the night before (a two-card job with cards 0 and 1
saw both), and no job of ours had used the node's cards in between (one stand-by link was given
a card there for two seconds and exited before it started anything). Of the four eight-card
nodes, two were left with eight usable cards. All three nodes were checked again the same
evening (20:55 to 21:00 CST, one short job each): ac024 showed seven of its eight cards, ac068
five of the six it gave, and the first card of ac089 did not answer within a minute. None had
been rebooted since (`scontrol show node <name>` prints `BootTime`), and Slurm still listed
each with its full count. They were reported to the site's help desk by email at 21:00 CST. A check of the cards at the start of every job is
what turns such a node from a mystery into one line in a log.

**A faulty node is the one the scheduler offers first.** Jobs die on it at once or stay away, so
it sits idle while the good nodes are busy. Two and a half hours after the card was lost, ac024
was idle and `sbatch --test-only` named it for a one-card job; with the node excluded the same
request was given ac039. So the list of nodes to avoid has to be right for every job a run will ever queue,
and that includes the ones its jobs queue themselves. Here a link hands its environment on to
its successors, and a node added to a waiting job with `scontrol` is in that job's own list
only: the links it queued that afternoon did not have it. The list now lives in `slurm/env.sh`
on the cluster (`export MAXGPT_EXCLUDE="ac089,ac024"`), which every link reads when it starts,
whatever it inherited. Take the node out again when the staff have repaired it.

**Looking at the cards without any vendor tool.** `xpumcli` is installed, but two files are
enough: `/sys/class/drm/card<N>/gt_act_freq_mhz` is 0 while a card idles, and
`/sys/class/drm/card<N>/device/hwmon/hwmon*/energy1_input` counts microjoules, so two readings
give the average power: 275 to 300 W for a card that trains, 30 to 55 W idle. Power below that
of the other cards in the same job means the card is being kept waiting.

**Small things.**
- `srun --jobid=<id> --overlap -n1 --input=none <command>` runs a command inside a job that is
  already running (to look at its processes or its cards). Without `--input=none`, `srun`
  swallows the rest of a script that is being piped into the shell.
- `nproc` answers 1 inside these jobs because `OMP_NUM_THREADS=1` is set. `taskset -cp $$` or
  `os.sched_getaffinity(0)` gives the job's real cores.
- A thread pinned by `CCL_WORKER_AFFINITY` shows in `top -H` under the process's name with a
  single core as its affinity. That is how the oneCCL worker was told apart from the rest.
- The compile cache is kept apart from the H100 one (`maxgpt-inductor-cache-xpu`). With a warm
  cache a job is training 15 to 60 seconds after its model is built.

**Additions, 7 and 8 Dec 2026.**
- The help desk answered the report of the four nodes with a bad card on 7 Dec: the GPUs are
  attached to the nodes over a composable PCIe fabric and sometimes drop out through user jobs,
  and a node is drained once the site is told. All four reported nodes (ac024, ac068, ac089,
  ac099) were draining that evening. Reporting is worth the email.
- Eight cards spread over four linked 2-card nodes (ac082, ac087, ac097, ac100) did not train:
  every node passed its card check, oneCCL came up, and then nothing for 21 minutes, no first
  exchange, until the time limit. Two linked 4-card nodes work with the same code. Not looked
  into further.
- Chat fine-tuning of the 1.09B model (65,536 tokens a step): one card 7,400 to 7,600 tokens per
  second, two linked cards 12,000, four linked cards 20,400. About 15 minutes pass between the
  start of the job and its first step. On a 2-card node whose cores were taken by other users'
  CPU jobs (89 of 96 allocated) the same job ran at 10,600 for a few hours.
- `--dependency=singleton` once more: three jobs of one name were queued as "four linked cards,
  else two, else one", the smaller ones with a later `--begin`. The four-card job could not start
  for two days, and the other two waited behind it with `Dependency=singleton(unfulfilled)`
  although nothing of that name was running. Cancelling the first released the second within
  seconds. `sbatch --test-only` had predicted starts 8 hours away for jobs that then started at once.
- Scoring a checkpoint on five benchmark test sets (19,472 questions) took 24 minutes on one
  card for two checkpoints, and such a job started within seconds.
- A one-page version of these notes for someone new: [aces_quick_start.md](aces_quick_start.md).

### Additions, 9 Dec 2026

- **A job over two nodes can hang before its first step, and it depends on which two nodes.**
  Eight cards over two `no_xelink` nodes worked twice on ac034 + ac102 (7 and 8 Dec). On 9 Dec the
  same job on ac039 + ac102 never got past the first barrier: every one of its 8 processes sat in
  oneCCL's set-up of the group (`ccl_comm::create_topo_subcomms`, `atl_ofi_comm::allgatherv`,
  inside `libpsm3-fi`), found with `py-spy dump --native` through `srun --jobid=<job> --overlap`.
  Both nodes showed the same network (one InfiniBand port, active, 200 Gb/s). An hour later the
  same job on ac101 + ac102 passed its check in 126 seconds and trained at 62,000 to 64,000
  tokens per second. Same symptom as the four 2-card nodes of 8 Dec. Cause not found.
  Rule: a job over several nodes proves itself on the side before it takes over anything
  (`MAXGPT_DRYRUN_STEPS=2` in `slurm/pretrain_chain.sbatch`: the trial hung, the run it was
  meant to take over kept training), and a pair that hung is left out the next time
  (`MAXGPT_EXCLUDE_ALSO=<node>` in front of `queue_run.sh`).
- **What a hand-over can cost on shared nodes.** When the two-day job on the two linked nodes
  ended, two short jobs of other users were ahead of its successor (17 and 2 minutes). In those
  minutes a CPU job took cores on one node and a one-card job a card on the other, so the
  successor, which needs both nodes whole, could not start; three hours later staff took one of
  the nodes out for testing. The run spent 36 minutes idle and 4.5 hours on four `gen4_fabric`
  cards at 33,000 tokens per second. The site does not reserve nodes on request as a rule; it
  offered to consider it once node failures were affecting a deadline.
- Maintenance windows are Slurm reservations: `scontrol show res` lists them days ahead. A job
  whose time limit reaches into one cannot start on those nodes, so a two-day job loses them two
  days before the window. Look before planning a long job.
- The four-card `gen4_fabric` node ac012 gave 32,000 to 33,900 tokens per second, the same as
  ac013 on 6 Dec.

### Additions, 10 Dec 2026

- **A reservation is used by attaching jobs to it, one by one.** The help desk reserved two nodes for our
  user. A job that was already waiting took them with `scontrol update JobId=<id> ReservationName=<name>` and
  started within seconds. A job without that setting cannot use reserved nodes, so a link that queues its own
  successor has to give the successor the reservation as well, and a time limit that ends before the
  reservation does: a job whose limit runs past the end of its reservation stays in line.
- **Reserved cards still count toward the 20 one user may hold.** The hand-over onto the reserved nodes needs
  the old and the new link running side by side for some minutes; other jobs of ours had to pause for it
  (`scancel --signal=USR1 --batch <id>` asks a job that traps the signal to checkpoint and stop).
- **A job whose time limit runs into a maintenance window of its node never starts there.** `scontrol show
  res` lists the windows. A two-day job stops being startable on a node two days before its window. Give such
  a link a limit that ends before the window (`queue_run.sh` takes `<cards>@<limit>`).
- **Two links worth the same: the newcomer takes the run over.** An 8-card link on one node (66,000 tokens a
  second) took the run from an 8-card link over two unlinked nodes (68,700) the moment its node came free.
  Where one kind should keep the run, give it the higher worth (`MAXGPT_PVC_WEIGHT`).
- **Never move the start of a waiting job that may already start (16 Dec 2026).** `scontrol update JobId=<id>
  StartTime=<any time>` takes the job out of the line until that time and also sets its waiting credit
  (`AccrueTime`) back to zero. Our ending link used to push the waiting one back by five minutes; another job,
  ranked well below ours, got onto one of the two nodes 30 seconds after they came free. `scontrol show job <id>`
  tells the two cases apart: `EligibleTime` in the past means it may start, so leave it alone; a parked job shows
  a time ahead and `AccrueTime=Unknown`.
- **`/tmp` is not shared between the login nodes.** A file copied to `/tmp` with `scp` was not there for the
  `ssh` that followed, which had landed on another login node. Use the project space or scratch.
