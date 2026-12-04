"""Tests scripts/gpu_preflight.py with stand-in cards. Run from maxgpt-ultra/:  python scripts/test_preflight.py"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from gpu_preflight import check   # noqa: E402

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
if rc != 0 or len(out) != 3 or "cuda:1 (Card 1): 79.5 of 81.6 GB free" not in out[1] or out[2] != "[preflight] 2 card(s) ready":
    fail(f"healthy: rc={rc} {out}")

print("[2] no card at all is a failure, whichever way it shows")
for cards in (Cards([], available=False), Cards([], available=True), Cards([(80.0, 81.6)], available=False)):
    rc, out = run(cards)
    if rc != 1 or "no CUDA device" not in out[-1]:
        fail(f"no card: rc={rc} {out}")

print("[3] a card that something else is using fails, and the check stops there")
seen = []
rc, out = run(Cards([(80.0, 81.6), (30.0, 81.6), (80.0, 81.6)]), work=lambda i: seen.append(i) or 1.0)
if rc != 1 or "cuda:1 (Card 1) FAILED: 30.0 of 81.6 GB free, 60 needed" not in out[-1] or seen != [0, 1]:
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
if rc != 1 or out[-1] != "[preflight] cuda:1 FAILED: RuntimeError: CUDA error: card 1 fell off the bus":
    fail(f"broken card: rc={rc} {out}")


def boom(i):
    raise ValueError("")


rc, out = run(Cards([(80.0, 81.6)]), work=boom)
if rc != 1 or out[-1] != "[preflight] cuda:0 FAILED: ValueError: ":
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
elif r.returncode != 1 or "no CUDA device is visible" not in r.stdout:
    fail(f"command: rc={r.returncode} {r.stdout} {r.stderr}")

print("ALL CHECKS PASSED")
