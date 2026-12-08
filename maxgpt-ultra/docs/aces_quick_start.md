# TAMU ACES in one page

For someone starting on this cluster with an ACCESS allocation, from a project that spent its first nine days
finding these things out. Every number was measured in December 2026 while training a
1.1B-parameter language model. The evidence, and everything left out here, is in
[aces_field_notes.md](aces_field_notes.md); the numbers in brackets are its sections.

## The five things that save the most

1. **Use the Intel GPUs unless you really need an H100.** Ask with `-p pvc --gres=gpu:pvc:N`.
   One Intel card did a quarter to a third of the work of an H100 at about a quarter of the hourly
   price, so a finished run costs about the same on either. The difference is the wait: Intel jobs
   of one to four cards started within a minute, H100 jobs waited hours to days. [4, 5, 11]
2. **Ask for little.** A job is charged, per hour it runs,
   `max(cores, memory / 5.08 GB) + 128 per H100` (30.56 per Intel card). Memory counts as cores:
   asking for 244 GB is charged like 48 cores. Two cores per GPU were enough for training. [4]

   | Job | SU per hour |
   |---|---|
   | 1 Intel card, 2 cores, 32 GB | 37 |
   | 4 Intel cards, 8 cores, 128 GB | 147 |
   | 1 H100, 2 cores, 32 GB | 134 |
   | a whole CPU node (96 cores) | 96 |

   One ACCESS credit is 8 SU. `myproject -m` shows the balance. Waiting in line costs nothing.
3. **The expensive mistake is a job that hangs.** You pay for the time a job runs. One of ours
   printed its last line and never exited: 8.5 hours, 835 SU, nobody noticed. Put `timeout`
   around steps whose length you know, set the time limit close to what the job needs, and make
   the job stop itself. A script watching from a laptop stops when the lid closes. [8]
4. **On the H100s short jobs start and long ones do not.** In a busy week a 20-minute one-GPU job
   started within about 3 hours, a 55-minute one within half a day, and nothing of 8 hours or
   more started for days. Save checkpoints, make the job able to resume, and queue hour-long
   pieces. On the Intel cards two-day jobs started without any of that. `sbatch --test-only`
   start times were wrong by hours: `sacct -a` shows what really started. [5]
5. **A big CPU job costs everyone on the allocation their place in line.** Priority in the queue
   falls with the CPU-hours the whole account has used, not its GPU-hours. One 96-core data build
   of ours (1,223 core-hours) dropped the account to about a quarter of its fair share for more
   than a week. Before a large CPU job, tell the people you share the account with. [5]

## Setting up, about an hour

- **Getting in** [1]: sign in at the ACES portal with your ACCESS account. SSH uses a certificate
  from the portal (Utilities, sshca) that lasts 49 hours, so it is renewed every other day. Two
  hops: the jump host on port 8822, then the login node.
- **Where files go** [2]: nothing big in `$HOME` (10 GB and 10,000 files). The Python environment
  and caches go on `$SCRATCH`, which runs out of *files* (250,000) long before bytes: an
  environment is about 33,000 files, a compile cache can reach 90,000. `showquota` shows both.
  The project space is shared by the whole allocation: make your own folder there and
  `chmod 700` it.
- **Software** [3]: `module purge; module load GCCcore/13.3.0 Python/3.12.3` before activating an
  environment, in every job. Compute nodes reach the internet only after `module load WebProxy`.
  The login nodes are fine for `pip` and small tests (one hour of CPU time per process).
- **First job**: 30 minutes on one card, running your real model for a few steps and printing
  its speed and peak memory. Plan from that number, not from a guess. [7]

## On the Intel cards [11]

- PyTorch needs Intel's build: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu`
  in its own environment, and the device is called `xpu`. Each card has 48 GB.
- **One card per job is the simple, cheap way.** Several one-card experiments side by side beat
  one job on several cards, and none of the points below apply to them.
- For several cards in one job, ask for cards that are linked to each other:
  `--constraint=xelink4` or `--constraint=xelink2`. Without a link, eight cards gave 64% of eight
  times one. The number of cards on a node does not tell you which kind it is:
  `sinfo -p pvc -N -o "%N %G %f"` does. Eight cards spread over four 2-card nodes hung at start.
- A node can look healthy and have a dead card, and it is the first one the scheduler offers.
  Check every card at the start of every job with a time limit on the check
  (`scripts/gpu_preflight.py`), and report a bad one to the help desk: once they had read the
  report they took all four of ours out of service.
- The 2- and 4-card nodes also run other people's CPU jobs, which can fill the cores while the
  cards sit free: `sinfo -N -p pvc -O "NodeList,StateCompact,GresUsed,CPUsState"`.
- One user may hold 20 Intel cards at a time, tests included.
- Never set oneCCL options that make the cards read each other's memory
  (`CCL_SYCL_FORCE_PCIE`). It took a card of a shared node out of service for everyone.

## Slurm traps [6]

- `--dependency=singleton` also makes a job wait behind earlier jobs of the same name that are
  still in line, not only running ones. "Best kind first, fallbacks after" under one name never
  starts the fallbacks.
- A list of nodes to avoid that is put on a waiting job with `scontrol update` is lost when that
  job queues its successor. Keep it in the settings file every job reads.
- `nproc` says 1 inside a job when `OMP_NUM_THREADS=1` is set. `taskset -cp $$` tells the truth.
- Under `set -o pipefail`, `something | grep -q pattern` can fail although the pattern was found.

## What you can copy from this repository [9]

| File | What it gives you |
|---|---|
| `slurm/aces/env.example.sh` | the modules, the proxy, the environment, caches on scratch |
| `scripts/gpu_preflight.py` | the check of every card, NVIDIA or Intel, with a time limit |
| `scripts/device_probe.py` | speed and peak memory of a model on one card |
| `slurm/pretrain_chain.sbatch` | a training job that stops cleanly before its time limit and resumes |
| `slurm/proxy_ab.sbatch` | an array of short one-card experiments with a watchdog |
