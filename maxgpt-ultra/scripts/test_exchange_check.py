"""Tests scripts/exchange_check.py on the CPU (gloo backend, three processes on this machine).

What it has to hold the checker to: a clean exchange passes on every process; a buffer that one
process corrupted at its head, its middle or its far end is reported by every process, with the
positions, across the borders of the chunks the comparison works in, for one piece and for
pieces; and the exit code says so.

    python scripts/test_exchange_check.py
"""
import os
import socket
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import exchange_check as X  # noqa: E402

import torch  # noqa: E402

CPU = torch.device("cpu")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def group(n: int, *args: str):
    """n workers with the environment torchrun would give them (torchrun's own launcher stalls on
    macOS). Returns ([exit codes], [output per worker])."""
    port = free_port()
    procs = []
    for r in range(n):
        env = dict(os.environ, RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(n), LOCAL_WORLD_SIZE=str(n),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS="2")
        procs.append(subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "exchange_check.py"), *args],
                                      env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    outs, codes = [], []
    for p in procs:
        try:
            out, _ = p.communicate(timeout=240)
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            raise AssertionError(f"a worker did not finish: exchange_check.py {' '.join(args)}")
        outs.append(out)
        codes.append(p.returncode)
    return codes, outs


def test_units() -> None:
    print("[1] sizes, the pattern and the comparison by themselves")
    for text, want in [("grad", 1_093_434_943), ("25MB", 6_553_600), ("4096MB+1024", 2 ** 30 + 1024),
                       ("4096MB-1024", 2 ** 30 - 1024), ("123", 123), (" 7 ", 7)]:
        assert X.parse_size(text) == want, (text, X.parse_size(text), want)
    for bad in ("0", "1MB-262144", "-5"):
        try:
            X.parse_size(bad)
        except ValueError:
            continue
        raise AssertionError(f"a size of {bad!r} was accepted")
    assert X.GRAD_VALUES * 4 > 2 ** 32, "the gradient in one piece is meant to be the case above 4 GiB"
    # the pattern depends on the position and, by more than a constant, on the process
    p0, p1 = X.pattern(torch, 0, 2000, 0, CPU), X.pattern(torch, 0, 2000, 1, CPU)
    assert p0.dtype == torch.float32 and int(p0.min()) >= 1 and int(p0.max()) <= X.MOD
    assert len(set(p0.tolist())) == X.MOD, "the pattern should take every value of its cycle"
    assert len(set((p1 - p0).tolist())) > 1, "two processes must not differ by a constant: misplaced data would go unseen"
    assert torch.equal(X.pattern(torch, 5000, 5100, 3, CPU), X.pattern(torch, 0, 5100, 3, CPU)[5000:]), "the pattern is a function of the position"
    # the expected sum is the sum of the patterns, and stays a whole number float32 holds exactly
    for world in (2, 8, 16):
        want = sum(X.pattern(torch, 100, 900, r, CPU).double() for r in range(world))
        assert torch.equal(X.expected(torch, 100, 900, world, CPU).double(), want), world
    assert 64 * (X.MOD + 64) < 2 ** 24, "the sums must stay below 2**24 for any group this could run in"
    # compare(): nothing wrong, then known positions wrong, with a chunk border inside the damage
    world, n, chunk = 3, 10_007, 1000
    buf = X.expected(torch, 0, n, world, CPU)
    res = X.compare(torch, buf, world, chunk=chunk)
    assert res == {"bad": 0, "first": None, "last": None, "sample": None, "n": n}, res
    for lo, hi in [(0, 1), (0, 37), (995, 1005), (4999, 7001), (n - 1, n), (n - 500, n)]:
        b = buf.clone()
        b[lo:hi] += 1.0
        res = X.compare(torch, b, world, chunk=chunk)
        assert (res["bad"], res["first"], res["last"]) == (hi - lo, lo, hi - 1), (lo, hi, res)
        i, got, due = res["sample"]
        assert i == lo and got == due + 1.0 and due == float(buf[lo]), res
        assert f"from position {lo:,} to {hi - 1:,}" in X.describe(res) and "WRONG" in X.describe(res)
    b = buf.clone()
    b[3] -= 1.0
    b[9000] += 2.0
    res = X.compare(torch, b, world, chunk=chunk)                    # two separate places: the range runs from one to the other
    assert (res["bad"], res["first"], res["last"]) == (2, 3, 9000), res
    # with an offset, as for the pieces of a larger run of positions
    part = X.expected(torch, 6000, 6400, world, CPU)
    assert X.compare(torch, part, world, offset=6000, chunk=150)["bad"] == 0
    assert X.compare(torch, part, world, offset=6001, chunk=150)["bad"] > 0, "a piece compared at the wrong offset must not pass"
    # fill() writes the pattern, whatever the chunk
    f = torch.empty(2503, dtype=torch.float32)
    X.fill(torch, f, 2, offset=40, chunk=100)
    assert torch.equal(f, X.pattern(torch, 40, 2543, 2, CPU))
    assert X.describe({"bad": 0}) == "every value right"
    # three readings: at once, after waiting for the card, after the pause and another wait; in that order
    calls, values = [], iter([{"bad": 5}, {"bad": 0}, {"bad": 7}])
    got = X.three_readings(lambda: (calls.append("read"), next(values))[1], lambda: calls.append("wait"), 2.5,
                           sleep=lambda secs: calls.append(("sleep", secs)))
    assert got == [{"bad": 5}, {"bad": 0}, {"bad": 7}], got
    assert calls == ["read", "wait", "read", ("sleep", 2.5), "wait", "read"], calls
    # a result is wrong when any of its readings is
    ok, bad = {"bad": 0}, {"bad": 3}
    assert not X.any_wrong([ok, ok, ok])
    for readings in ([bad, ok, ok], [ok, bad, ok], [ok, ok, bad]):
        assert X.any_wrong(readings), readings


def test_group() -> None:
    n = 3_000_001
    base = ["--sizes", str(n), "--pieces-mb", "1", "--repeats", "1", "--settle", "0.1", "--chunk", "100003"]
    print("[2] three processes, a clean exchange: every process leaves with 0")
    codes, outs = group(3, *base)
    assert codes == [0, 0, 0], (codes, outs[0][-1500:])
    text = outs[0]
    assert f"one piece of {n:,} values (11.4 MB), pass 1: every value right on every process" in text, text
    assert f"12 pieces of 1 MB ({n:,} values), pass 1: every value right on every process" in text, text
    assert "RESULT: every value of every exchange was right" in text and "FAILED" not in "".join(outs), text

    k = n // 1000
    per = 2 ** 20 // 4
    last_piece = n - 11 * per
    kp_mid, kp_last = per // 1000, max(1, last_piece // 1000)
    cases = {
        "head": (0, (0, k - 1), (0, kp_mid - 1)),
        "middle": (1, (n // 2, n // 2 + k - 1), (6 * per + per // 2, 6 * per + per // 2 + kp_mid - 1)),
        "tail": (2, (n - k, n - 1), (n - kp_last, n - 1)),
    }
    for part, (who, one, pieces) in cases.items():
        print(f"[3] process {who} corrupts the {part} of its buffer: every process reports it, with the positions")
        codes, outs = group(3, *base, "--break", f"{who}:{part}")
        assert codes == [1, 1, 1], (part, codes, outs[0][-1500:])
        for r, text in enumerate(outs):
            want_one = (f"FAILED one piece of {n:,} values (11.4 MB), pass 1: read at once: {one[1] - one[0] + 1:,} of {n:,} values WRONG, "
                        f"from position {one[0]:,} to {one[1]:,} ")
            want_pieces = (f"FAILED 12 pieces of 1 MB ({n:,} values), pass 1: read at once: {pieces[1] - pieces[0] + 1:,} of {n:,} values WRONG, "
                           f"from position {pieces[0]:,} to {pieces[1]:,} ")
            assert want_one in text, (part, r, want_one, text[-2500:])
            assert want_pieces in text, (part, r, want_pieces, text[-2500:])
        assert "pass 1: WRONG on 3 of 3 processes" in outs[0] and "RESULT: AT LEAST ONE EXCHANGE WAS WRONG" in outs[0], outs[0]

    print("[4] a corruption in one mode only: the other mode still passes, and the exit code is still 1")
    codes, outs = group(3, "--sizes", str(n), "--pieces-mb", "0", "--repeats", "1", "--settle", "0.1", "--break", "1:tail")
    assert codes == [1, 1, 1] and "pieces of" not in outs[0], (codes, outs[0][-800:])
    for mode, wrong, right in [("pieces", "12 pieces of 1 MB", "one piece of"), ("one", "one piece of", "12 pieces of 1 MB")]:
        codes, outs = group(3, *base, "--break", f"1:middle:{mode}")
        assert codes == [1, 1, 1], (mode, codes, outs[0][-1200:])
        lines = [l for l in outs[0].splitlines() if l.startswith("[check 0/3]") and "pass 1:" in l and "FAILED" not in l]
        assert any(wrong in l and "WRONG on 3 of 3 processes" in l for l in lines), (mode, lines)
        assert any(right in l and "every value right on every process" in l for l in lines), (mode, lines)
    for bad in ("1", "1:top", "1:tail:both", "1:tail:one:x", "x:tail"):
        codes, outs = group(1, "--sizes", "100", "--pieces-mb", "0", "--break", bad)        # 2: a bad argument, not "an exchange was wrong"
        assert codes == [2] and "--break takes" in outs[0] and "[check" not in outs[0], (bad, codes, outs[0][-300:])
    codes, outs = group(2, "--sizes", "1000", "--pieces-mb", "0", "--repeats", "2", "--settle", "0")
    assert codes == [0, 0] and outs[0].count("every value right on every process") == 2, (codes, outs[0])


if __name__ == "__main__":
    test_units()
    test_group()
    print("ALL CHECKS PASSED")
