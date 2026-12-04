"""Tests scripts/gpu_preflight.py with stand-in cards. Run from maxgpt-ultra/:  python scripts/test_preflight.py"""
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from gpu_preflight import build_parser, check, expected_cards, pick_backend, start_watchdog   # noqa: E402

GB = 2**30


class Cards:
    """Stand-in for torch.cuda: a list of (free GB, total GB) per card."""
    def __init__(self, cards, available=True, broken=()):
        self.cards, self.available, self.broken = cards, available, set(broken)

    def is_available(self): return self.available
    def device_count(self): return len(self.cards)
    def get_device_name(self, i): return f"Card {i}"

    def mem_get_info(self, i):
        if i in self.broken:
            raise RuntimeError(f"CUDA error: card {i} fell off the bus\nmore lines")
        return int(self.cards[i][0] * GB), int(self.cards[i][1] * GB)


def run(cards, work=lambda i: 1.0, min_free=60.0):
    lines = []
    return check(cards, work, min_free, say=lines.append), lines


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


print("[1] healthy cards pass, each is named with its free memory")
rc, out = run(Cards([(80.0, 81.6), (79.5, 81.6)]))
if rc != 0 or len(out) != 3 or "card 1 (Card 1): 79.5 of 81.6 GB free" not in out[1] or out[2] != "[preflight] 2 card(s) ready":
    fail(f"healthy: rc={rc} {out}")

print("[2] no card at all is a failure, whichever way it shows")
for cards in (Cards([], available=False), Cards([], available=True), Cards([(80.0, 81.6)], available=False)):
    rc, out = run(cards)
    if rc != 1 or out != ["[preflight] no GPU is visible to this job"]:
        fail(f"no card: rc={rc} {out}")

print("[3] a card that something else is using fails, and the check stops there")
seen = []
rc, out = run(Cards([(80.0, 81.6), (30.0, 81.6), (80.0, 81.6)]), work=lambda i: seen.append(i) or 1.0)
if rc != 1 or "card 1 (Card 1) FAILED: 30.0 of 81.6 GB free, 60 needed" not in out[-1] or seen != [0, 1]:
    fail(f"busy card: rc={rc} {out} {seen}")
rc, out = run(Cards([(60.0, 81.6)]))
if rc != 0:
    fail(f"exactly the needed memory must pass: rc={rc} {out}")
rc, out = run(Cards([(59.9, 81.6)]))
if rc != 1:
    fail(f"just under the needed memory must fail: rc={rc} {out}")
rc, out = run(Cards([(30.0, 81.6)]), min_free=8.0)
if rc != 0:
    fail(f"the needed memory is a setting: rc={rc} {out}")

print("[4] a card that raises, or computes nonsense, fails with one line")
rc, out = run(Cards([(80.0, 81.6), (80.0, 81.6)], broken=[1]))
if rc != 1 or out[-1] != "[preflight] card 1 FAILED: RuntimeError: CUDA error: card 1 fell off the bus":
    fail(f"broken card: rc={rc} {out}")


def boom(i):
    raise ValueError("")


rc, out = run(Cards([(80.0, 81.6)]), work=boom)
if rc != 1 or out[-1] != "[preflight] card 0 FAILED: ValueError: ":
    fail(f"an error without a message: rc={rc} {out}")
for bad in (float("nan"), float("inf")):
    rc, out = run(Cards([(80.0, 81.6)]), work=lambda i: bad)
    if rc != 1 or "a matrix product came back as" not in out[-1]:
        fail(f"nonsense result {bad}: rc={rc} {out}")

print("[5] as a command on a machine without CUDA it exits 1 and says why")
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "gpu_preflight.py"), "--min-free-gb", "60"],
                   capture_output=True, text=True)
import torch   # noqa: E402
if torch.cuda.is_available():
    print("    (this machine has CUDA: skipped)")
elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
    print("    (this machine has an Intel GPU: skipped)")
elif r.returncode != 1 or "no GPU is visible" not in r.stdout:
    fail(f"command: rc={r.returncode} {r.stdout} {r.stderr}")

print("[6] the kind of card is picked by what the machine has: NVIDIA first, then Intel")


class FakeTorch:
    def __init__(self, cuda_ok, xpu_ok):
        self.cuda = Cards([(80.0, 81.6)], available=cuda_ok)
        if xpu_ok is not None:
            self.xpu = Cards([(47.0, 48.0)], available=xpu_ok)


for cuda_ok, xpu_ok, want in ((True, True, "cuda"), (True, None, "cuda"), (False, True, "xpu"),
                              (False, False, "cuda"), (False, None, "cuda")):
    ft = FakeTorch(cuda_ok, xpu_ok)
    kind, mod = pick_backend(ft)
    if kind != want or mod is not getattr(ft, want):
        fail(f"backend with cuda={cuda_ok} xpu={xpu_ok}: got {kind}, wanted {want}")

print("[7] a card that does not answer: the check fails after its time limit and names the card")


def timed(cards, work, seconds, wait=0.0):
    """Run check under a watchdog that records instead of leaving; returns (exit codes asked for, lines)."""
    progress, left, lines = {"card": None}, [], []
    stop = start_watchdog(seconds, progress, say=lines.append, leave=left.append, backstop=False)
    check(cards, work, 60.0, say=lines.append, progress=progress)
    stop()
    time.sleep(wait)
    return left, lines


left, lines = timed(Cards([(80.0, 81.6), (80.0, 81.6), (80.0, 81.6)]), lambda i: (time.sleep(0.8) if i == 1 else None) or 1.0, 0.3)
if left != [1] or "[preflight] FAILED: no result after 0.3 s (card 1 did not answer)" not in lines:
    fail(f"a card that hangs: asked to leave with {left}, said {lines}")
if not lines[0].startswith("[preflight] card 0 (Card 0): 80.0 of 81.6 GB free"):
    fail(f"the cards before the one that hangs are still reported: {lines}")
left, lines = timed(Cards([(80.0, 81.6), (80.0, 81.6)]), lambda i: 1.0, 0.3, wait=0.6)
if left or any("no result" in l for l in lines) or lines[-1] != "[preflight] 2 card(s) ready":
    fail(f"a check that ends in time must not be failed afterwards: {left} {lines}")
left, lines = timed(Cards([(80.0, 81.6)]), lambda i: time.sleep(0.5) or 1.0, 0)
if left or lines[-1] != "[preflight] 1 card(s) ready":
    fail(f"a time limit of 0 is no limit: {left} {lines}")
progress, left, lines = {"card": None}, [], []
stop = start_watchdog(0.2, progress, say=lines.append, leave=left.append, backstop=False)
time.sleep(0.5)
stop()
if left != [1] or lines != ["[preflight] FAILED: no result after 0.2 s (the cards were still being counted)"]:
    fail(f"a hang before the first card: {left} {lines}")

print("[8] the same through the command's own path: the process ends with exit code 1, also when the card hangs inside a call that keeps the interpreter's lock")
driver = r"""
import ctypes, sys, time
sys.path.insert(0, sys.argv[1])
import gpu_preflight

class X:
    def t(self): return self
    def __matmul__(self, other): return self
    def float(self): return self
    def diagonal(self): return self
    def sum(self): return self
    def item(self): return 1.0

class Cuda:
    def is_available(self): return True
    def device_count(self): return 2
    def get_device_name(self, i): return f"Card {i}"
    def mem_get_info(self, i):
        if i == 1 and sys.argv[2] == "sleeps":
            time.sleep(30)
        if i == 1 and sys.argv[2] == "keeps the lock":
            ctypes.PyDLL(None).sleep(30)          # a C call that does not release the interpreter's lock
        return 80 * 2**30, 82 * 2**30

class Torch:
    cuda = Cuda()
    randn = staticmethod(lambda *a, **k: X())

sys.modules["torch"] = Torch                      # what the command imports
sys.exit(gpu_preflight.main(["--min-free-gb", "60"] + sys.argv[3:]))
"""
CLEAN = {k: v for k, v in os.environ.items() if k not in ("ZE_AFFINITY_MASK", "CUDA_VISIBLE_DEVICES", "SLURM_GPUS_ON_NODE")}
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "driver.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(driver)
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, path, here, "answers", "--min-free-gb", "90"], capture_output=True, text=True, timeout=25, env=CLEAN)
    if r.returncode != 1 or "card 0 (Card 0) FAILED: 80.0 of 82.0 GB free, 90 needed" not in r.stdout:
        fail(f"driver, more room asked for than the cards have: rc={r.returncode} {r.stdout} {r.stderr}")
    for mode, limit in (("answers", []), ("sleeps", ["--timeout", "0.5"]), ("keeps the lock", ["--timeout", "0.5"])):
        t0 = time.time()
        r = subprocess.run([sys.executable, path, here, mode] + limit, capture_output=True, text=True, timeout=25, env=CLEAN)
        took = time.time() - t0
        if mode == "answers":
            if r.returncode != 0 or "[preflight] 2 card(s) ready" not in r.stdout or "no result" in r.stdout:
                fail(f"driver, healthy cards: rc={r.returncode} {r.stdout} {r.stderr}")
            continue
        if r.returncode != 1 or took > 10 or "[preflight] card 0 (Card 0): 80.0 of 82.0 GB free" not in r.stdout:
            fail(f"driver, a card that {mode}: rc={r.returncode} after {took:.1f} s: {r.stdout} {r.stderr}")
        if mode == "sleeps" and "[preflight] FAILED: no result after 0.5 s (card 1 did not answer)" not in r.stdout:
            fail(f"driver, a card that sleeps: the line that names the card is missing: {r.stdout} {r.stderr}")
        if mode == "keeps the lock" and "Timeout" not in r.stderr:
            fail(f"driver, a card that keeps the lock: expected the last resort's own report on stderr: {r.stderr}")
if build_parser().parse_args([]).timeout != 120.0:
    fail("without --timeout the check must still have a limit: two minutes")

print("[9] a card that is gone: fewer cards visible than the job was given is a failure")
GONE = "[preflight] FAILED: this job was given 8 cards and only 7 can be seen: a card of this node is not usable"
seven = Cards([(48.0, 48.0)] * 7)
seen = []
lines = []
rc = check(seven, lambda i: seen.append(i) or 1.0, 40.0, say=lines.append, expect=8)
if rc != 1 or lines != [GONE] or seen:
    fail(f"seven of eight: rc={rc} {lines} {seen}")
for cards, expect in ((seven, 7), (seven, 0), (Cards([(48.0, 48.0)] * 8), 7)):
    lines = []
    rc = check(cards, lambda i: 1.0, 40.0, say=lines.append, expect=expect)
    if rc != 0 or lines[-1] != f"[preflight] {cards.device_count()} card(s) ready":
        fail(f"{cards.device_count()} cards with {expect} expected must pass: rc={rc} {lines}")
for kind, env, want in (
        ("xpu", {"ZE_AFFINITY_MASK": "0,1,2,3,4,5,6,7", "SLURM_GPUS_ON_NODE": "8"}, 8),
        ("xpu", {"ZE_AFFINITY_MASK": "4", "SLURM_GPUS_ON_NODE": "8"}, 1),          # narrowed by hand to look at one card
        ("xpu", {"ZE_AFFINITY_MASK": "0.0,0.1,1.0"}, 2),                            # halves of two cards
        ("xpu", {"ZE_AFFINITY_MASK": " 0 , 1 ,"}, 2),
        ("xpu", {"ZE_AFFINITY_MASK": "", "SLURM_GPUS_ON_NODE": "4"}, 4),
        ("xpu", {"SLURM_GPUS_ON_NODE": " 4 "}, 4),
        ("xpu", {"CUDA_VISIBLE_DEVICES": "0,1", "SLURM_GPUS_ON_NODE": "8"}, 8),    # the other kind's list says nothing here
        ("cuda", {"CUDA_VISIBLE_DEVICES": "0,1,2", "SLURM_GPUS_ON_NODE": "4"}, 3),
        ("cuda", {"CUDA_VISIBLE_DEVICES": "GPU-a.1,GPU-a.2"}, 2),                   # a dot in an NVIDIA name is part of the name
        ("cuda", {"ZE_AFFINITY_MASK": "0", "SLURM_GPUS_ON_NODE": "2"}, 2),
        ("cuda", {"CUDA_VISIBLE_DEVICES": "-1", "SLURM_GPUS_ON_NODE": "2"}, 2),
        ("cuda", {"CUDA_VISIBLE_DEVICES": "NoDevFiles"}, 0),
        ("xpu", {}, 0),
        ("xpu", {"SLURM_GPUS_ON_NODE": "all"}, 0),
        ("xpu", {"SLURM_GPUS_ON_NODE": "-2"}, 0)):
    got = expected_cards(kind, env)
    if got != want:
        fail(f"expected_cards({kind!r}, {env}) = {got}, not {want}")
with tempfile.TemporaryDirectory() as tmp:          # through the command: its stand-in machine has two NVIDIA cards
    path = os.path.join(tmp, "driver.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(driver)
    here = os.path.dirname(os.path.abspath(__file__))
    two = "[preflight] 2 card(s) ready"
    gone = "[preflight] FAILED: this job was given 3 cards and only 2 can be seen"
    for env, args, rc_want, line in (
            ({"CUDA_VISIBLE_DEVICES": "0,1,2"}, [], 1, gone),
            ({"SLURM_GPUS_ON_NODE": "3"}, [], 1, gone),
            ({"CUDA_VISIBLE_DEVICES": "0,1"}, [], 0, two),
            ({"CUDA_VISIBLE_DEVICES": "0,1,2"}, ["--expect", "0"], 0, two),
            ({"CUDA_VISIBLE_DEVICES": "0,1,2"}, ["--expect", "2"], 0, two),
            ({}, ["--expect", "3"], 1, gone),
            ({"CUDA_VISIBLE_DEVICES": "0,1,2"}, ["--expect", "-1"], 0, two)):
        r = subprocess.run([sys.executable, path, here, "answers"] + args, capture_output=True, text=True, timeout=25, env={**CLEAN, **env})
        if r.returncode != rc_want or line not in r.stdout:
            fail(f"driver with {env} {args}: rc={r.returncode}, wanted {rc_want} and {line!r}: {r.stdout} {r.stderr}")

print("ALL CHECKS PASSED")
