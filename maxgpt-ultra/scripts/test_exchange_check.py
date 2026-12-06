"""Tests scripts/exchange_check.py on the CPU (gloo backend, three processes on this machine),
and the use the trainer makes of it (settle_bucket_setting in train/dist.py).

What it has to hold the checker to: a clean exchange passes on every process; a buffer that one
process corrupted at its head, its middle or its far end is reported by every process, with the
positions, across the borders of the chunks the comparison works in, for one piece and for
pieces; and the exit code says so.

What it has to hold the trainer's check to: "whole" (the gradient as one piece) comes back only
after a test exchange of the gradient's size came back right on every process; a wrong one piece
with right 25 MB pieces sets the setting aside on EVERY process, also when one process alone saw
the damage; wrong pieces as well stop the job; a group that spans nodes is refused before any
exchange; and any other setting passes through untouched and untested.

And the way out (cleanup in train/dist.py): a group of Intel cards over several nodes leaves by a
barrier and a hard exit with code 0, every other group by destroying itself.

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


def launch(n: int, argv: list, per_node: int = 0):
    """n workers with the environment torchrun would give them (torchrun's own launcher stalls on
    macOS); `per_node` of them say they share a node (all of them unless given). Returns
    ([exit codes], [output per worker])."""
    port = free_port()
    procs = []
    for r in range(n):
        local = per_node or n
        env = dict(os.environ, RANK=str(r), LOCAL_RANK=str(r % local), WORLD_SIZE=str(n), LOCAL_WORLD_SIZE=str(local),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        if sys.platform == "darwin":
            env["GLOO_SOCKET_IFNAME"] = "lo0"
        procs.append(subprocess.Popen([sys.executable, *argv], env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True))
    outs, codes = [], []
    for p in procs:
        try:
            out, _ = p.communicate(timeout=240)
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            raise AssertionError(f"a worker did not finish: {' '.join(argv[-3:])}")
        outs.append(out)
        codes.append(p.returncode)
    return codes, outs


def group(n: int, *args: str):
    """n processes of scripts/exchange_check.py as one group."""
    return launch(n, [os.path.join(ROOT, "scripts", "exchange_check.py"), *args])


MODEL_IN, MODEL_OUT = 4000, 5000                    # the workers' model: 20,005,000 values, 76 MB, four pieces of 25 MB
GRAD = MODEL_IN * MODEL_OUT + MODEL_OUT


def worker(mode: str) -> None:
    """One process of a group that asks train/dist.py what `ddp_bucket_mb` it may use. The mode
    says which test exchange is damaged, and how: "onewrong:1" is process 1 handing in a damaged
    buffer for the one piece (every process then sees a wrong sum), "spoiled:2" a result that is
    damaged on process 2 alone, "bothwrong" and "spoiledboth" the same for the 25 MB pieces too."""
    sys.path.insert(0, ROOT)
    from train import dist as D
    info = D.init_distributed("cpu")
    rank = info["rank"]
    kind, _, who = mode.partition(":")
    who = int(who) if who else -1
    torch.manual_seed(0)
    model = torch.nn.Linear(MODEL_IN, MODEL_OUT)
    calls = []
    real = D.prove_exchange

    def far_end(bufs) -> None:                      # the last thousandth of the last buffer, where the two-node test found it
        b = bufs[-1]
        k = max(1, b.numel() // 1000)
        b[b.numel() - k:] += 1.0

    def prove(n, dev, mb):
        calls.append((n, mb))
        hit = far_end if rank == who else None
        if kind in ("pieceswrong", "piecesboth"):        # across nodes: the 40 MB pieces damaged, or those and the 25 MB ones
            return real(n, dev, mb, settle=0.05, tamper=hit if (mb == 40 or kind == "piecesboth") else None)
        if kind in ("onewrong", "bothwrong"):
            return real(n, dev, mb, settle=0.05, tamper=hit if (mb == 0 or kind == "bothwrong") else None)
        if kind in ("spoiled", "spoiledboth"):
            return real(n, dev, mb, settle=0.05, spoil=hit if (mb == 0 or kind == "spoiledboth") else None)
        return real(n, dev, mb, settle=0.05)

    setting = {"number": 40, "unset": None, "other": "25", "small": 25, "pieceswrong": 40, "piecesboth": 40,
               "huge": 4096}.get(kind, " Whole " if kind == "spelled" else "whole")
    try:
        got = D.settle_bucket_setting(model, setting, prove=prove)
        print(f"[w{rank}] RESULT {got!r} after {len(calls)} test exchange(s) {calls}", flush=True)
    except RuntimeError as e:
        print(f"[w{rank}] RAISED {e} | after {len(calls)} test exchange(s) {calls}", flush=True)
    D.cleanup()


def settle(n: int, mode: str, per_node: int = 0):
    """n workers (above) as one group; returns their outputs after checking that all of them left cleanly."""
    codes, outs = launch(n, [os.path.abspath(__file__), "--worker", mode], per_node=per_node)
    assert codes == [0] * n, (mode, codes, [o[-1200:] for o in outs])
    return outs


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
    # the borders of the pieces
    assert X.cuts(10) == [(0, 10)] and X.cuts(10, 0) == [(0, 10)], X.cuts(10)
    assert X.cuts(10, 4) == [(0, 4), (4, 8), (8, 10)] and X.cuts(8, 4) == [(0, 4), (4, 8)] and X.cuts(3, 5) == [(0, 3)]
    # several buffers as one run of positions: nothing wrong, damage in one piece, damage in two
    world, borders = 3, X.cuts(2500, 1000)
    def pieces():
        return [(lo, X.expected(torch, lo, hi, world, CPU)) for lo, hi in borders]
    res = X.compare_parts(torch, pieces(), world, chunk=300)
    assert res == {"bad": 0, "first": None, "last": None, "sample": None, "n": 2500}, res
    parts = pieces()
    parts[1][1][7:9] += 1.0                                     # positions 1,007 and 1,008
    res = X.compare_parts(torch, parts, world, chunk=300)
    assert (res["bad"], res["first"], res["last"], res["sample"][0]) == (2, 1007, 1008, 1007), res
    parts[2][1][499] -= 2.0                                     # and the very last position, 2,499
    parts[0][1][0:3] += 1.0                                     # and the first three
    res = X.compare_parts(torch, parts, world, chunk=300)
    assert (res["bad"], res["first"], res["last"], res["sample"][0], res["n"]) == (6, 0, 2499, 0, 2500), res
    assert res["sample"][1] == res["sample"][2] + 1.0, res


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


def results(outs: list) -> list:
    """The RESULT or RAISED line of each worker, without its "[wN] " prefix."""
    got = []
    for r, text in enumerate(outs):
        lines = [l for l in text.splitlines() if l.startswith(f"[w{r}] ")]
        assert len(lines) == 1, (r, text[-1500:])
        got.append(lines[0][len(f"[w{r}] "):])
    return got


def test_trainer_check() -> None:
    sys.path.insert(0, ROOT)
    from train import dist as D

    print("[5] the trainer's side: what counts as a group across nodes, and how large its gradient is")
    for env, want in [({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "4"}, True), ({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}, False),
                      ({"WORLD_SIZE": "8"}, False), ({}, False), ({"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1"}, True),
                      ({"WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1"}, False)]:
        assert D.spans_nodes(env) is want, (env, D.spans_nodes(env))
    lin = torch.nn.Linear(MODEL_IN, MODEL_OUT)
    assert D.gradient_values(lin) == GRAD == 20_005_000, D.gradient_values(lin)
    lin.weight.requires_grad_(False)                             # a frozen tensor has no gradient to send
    assert D.gradient_values(lin) == MODEL_OUT, D.gradient_values(lin)
    assert D.gradient_values(torch.nn.Linear(10, 10).double()) == 220, "110 float64 values are 880 bytes, 220 float32 values"
    half = torch.nn.Module()
    half.p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float16))
    assert D.gradient_values(half) == 2, "6 bytes need 2 float32 values, not 1"
    def never(*a, **k):
        raise AssertionError("a single process has no exchange to test")
    assert D.settle_bucket_setting(torch.nn.Linear(4, 4), "whole", prove=never) == "whole"
    assert D.settle_bucket_setting(torch.nn.Linear(4, 4), 40, prove=never) == 40

    size = f"one piece of {GRAD:,} values (76 MB)"
    one, both = [(GRAD, 0.0)], [(GRAD, 0.0), (GRAD, 25.0)]
    print("[6] three processes, a clean exchange: 'whole' comes back on every process after one test of the gradient's size")
    for mode in ("clean", "spelled"):
        outs = settle(3, mode)
        want = "RESULT 'whole'" if mode == "clean" else "RESULT ' Whole '"
        assert results(outs) == [f"{want} after 1 test exchange(s) {one}"] * 3, results(outs)
        said = [l for l in "".join(outs).splitlines() if l.startswith("[train")]
        assert len(said) == 1 and said[0].startswith(f"[train] exchange check: {size} came back right in every value on all 3 processes "
                                                     f"(the exchange took ") and said[0].endswith("so the gradient travels as one piece"), said
        assert said[0] in outs[0], "the line is the first process's to say"

    k_one = GRAD // 1000
    last_piece = GRAD - 3 * (25 * 2 ** 20 // 4)
    k_piece = last_piece // 1000
    wrong_one = (f"EXCHANGE CHECK, {size}: read at once: {k_one:,} of {GRAD:,} values WRONG, from position {GRAD - k_one:,} to "
                 f"{GRAD - 1:,} (at {GRAD - k_one:,}: ")
    wrong_pieces = (f"EXCHANGE CHECK, 4 pieces of 25 MB: read at once: {k_piece:,} of {GRAD:,} values WRONG, from position "
                    f"{GRAD - k_piece:,} to {GRAD - 1:,} (at {GRAD - k_piece:,}: ")
    print("[7] process 1 hands in a damaged buffer for the one piece: every process sets 'whole' aside and says where the damage is")
    outs = settle(3, "onewrong:1")
    assert results(outs) == [f"RESULT None after 2 test exchange(s) {both}"] * 3, results(outs)
    for r, text in enumerate(outs):
        assert f"[train r{r}] {wrong_one}" in text, (r, text[-1500:])
        assert "4 pieces of 25 MB:" not in text, "the pieces were right: no process has anything to say about them"
    aside = (f"[train] EXCHANGE CHECK FAILED: {size} came back with wrong values on 3 of 3 processes. The same values in 4 pieces "
             f"of 25 MB came back right on all of them, so ddp_bucket_mb: whole is set aside for this job and the gradient travels "
             f"in pieces of 25 MB.")
    assert aside in outs[0] and "exchange check: one piece" not in "".join(outs), outs[0][-1500:]
    assert "EXCHANGE CHECK FAILED" not in outs[1] + outs[2], "the verdict is the first process's to give, once"

    print("[8] the one piece comes back damaged on process 2 alone: all three still set 'whole' aside, and only process 2 names it")
    outs = settle(3, "spoiled:2")
    assert results(outs) == [f"RESULT None after 2 test exchange(s) {both}"] * 3, results(outs)
    assert f"[train r2] {wrong_one}" in outs[2], outs[2][-1500:]
    assert "EXCHANGE CHECK, one piece" not in outs[0] + outs[1], "a process that read nothing wrong has no positions to give"
    assert aside.replace("on 3 of 3 processes", "on 1 of 3 processes") in outs[0], outs[0][-1500:]

    print("[9] the 25 MB pieces come back wrong as well: every process stops, with the count of both tests")
    outs = settle(3, "bothwrong:0")
    stop = (f"RAISED the exchange between these cards is not exact: {size} came back wrong on 3 of 3 processes and pieces of 25 MB "
            f"on 3. Nothing trained here could be trusted. | after 2 test exchange(s) {both}")
    assert results(outs) == [stop] * 3, results(outs)
    for r, text in enumerate(outs):
        assert f"[train r{r}] {wrong_one}" in text and f"[train r{r}] {wrong_pieces}" in text, (r, text[-1500:])
    assert "set aside" not in "".join(outs)
    outs = settle(3, "spoiledboth:1")
    assert results(outs) == [stop.replace("on 3 of 3 processes", "on 1 of 3 processes").replace("pieces of 25 MB on 3.", "pieces of 25 MB on 1.")] * 3, results(outs)
    assert f"[train r1] {wrong_pieces}" in outs[1] and "EXCHANGE CHECK, 4 pieces" not in outs[0] + outs[2], outs[1][-1500:]

    print("[10] a group with processes on two nodes: 'whole' is refused on every process before any exchange")
    outs = settle(4, "clean", per_node=2)
    refused = ("RAISED ddp_bucket_mb: whole is for one node, and this group of 4 processes has 2 on this one: across nodes one piece "
               "above 4 GiB came back wrong (docs/aces_field_notes.md, section 11). Take the setting out of the config for this run. "
               "| after 0 test exchange(s) []")
    assert results(outs) == [refused] * 4, results(outs)

    print("[11] on one node any other setting passes through untouched and untested; across nodes so do PyTorch's own pieces")
    for mode, want in (("number", "40"), ("unset", "None"), ("other", "'25'"), ("small", "25")):
        for per_node in ((0, 1) if mode != "number" else (0,)):
            outs = settle(2, mode, per_node=per_node)
            assert results(outs) == [f"RESULT {want} after 0 test exchange(s) []"] * 2, (mode, per_node, results(outs))
            assert "[train" not in "".join(outs)

    print("[12] across nodes, pieces above 25 MB are proven on those nodes first, and kept only if exact")
    n12 = MODEL_IN * MODEL_OUT + MODEL_OUT
    outs = settle(4, "number", per_node=2)
    assert results(outs) == [f"RESULT 40 after 1 test exchange(s) [({n12}, 40.0)]"] * 4, results(outs)
    said = "".join(outs)
    assert said.count("[train] exchange check across nodes:") == 1 and "in 2 pieces of 40 MB came back right in every value on all 4 processes" in said, said[-1500:]
    outs = settle(4, "pieceswrong:3", per_node=2)                    # one process hands in a damaged piece: every process sees it
    assert results(outs) == [f"RESULT None after 2 test exchange(s) [({n12}, 40.0), ({n12}, 25.0)]"] * 4, results(outs)
    said = "".join(outs)
    assert said.count("[train] EXCHANGE CHECK FAILED:") == 1 and "in pieces of 40 MB came back with wrong values on 4 of 4 processes across nodes" in said \
        and "ddp_bucket_mb: 40 is set aside for this job" in said, said[-1500:]
    outs = settle(4, "piecesboth:1", per_node=2)
    assert all(r.startswith("RAISED the exchange between these nodes is not exact:") and "on 4 of 4 processes in pieces of 40 MB and on 4 in pieces of 25 MB" in r
               for r in results(outs)), results(outs)
    outs = settle(4, "huge", per_node=2)                              # at or above 4 GiB: refused before any exchange
    assert all(r.startswith("RAISED ddp_bucket_mb: 4096 for a group of 4 processes across nodes") and r.endswith("| after 0 test exchange(s) []")
               for r in results(outs)), results(outs)
    outs = settle(2, "huge", per_node=0)                              # on one node a number is still the config's business
    assert results(outs) == ["RESULT 4096 after 0 test exchange(s) []"] * 2, results(outs)


LEAVER = """
import atexit, sys
sys.path.insert(0, {root!r})
from train import dist as D
atexit.register(lambda: print("AN EXIT HANDLER RAN", flush=True))
D.is_distributed = lambda: True
D._flag_device = lambda: {device!r}
D.barrier = lambda: print("barrier", flush=True)
D.dist.destroy_process_group = lambda: print("destroyed", flush=True)
sys.stdout.write("written and not flushed\\n")
D.cleanup(environ={env!r})
print("came back from cleanup", flush=True)
"""


def test_leaving() -> None:
    sys.path.insert(0, ROOT)
    from train import dist as D

    print("[13] leaving the group: across nodes on Intel cards a barrier, the output flushed, then a hard exit; everywhere else the group is destroyed")
    two, one = {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "4"}, {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}

    class Out:                                          # stands in for a stream: only says when it was flushed
        def __init__(self, name, calls): self.name, self.calls = name, calls
        def flush(self): self.calls.append("flush " + self.name)
        def write(self, text): pass

    saved = (D.is_distributed, D._flag_device, D.barrier, D.dist.destroy_process_group)
    try:
        for distributed, device, env, want in [
                (True, "xpu", two, ["barrier", "flush out", "flush err", ("leave", 0)]),
                (True, "xpu", one, ["destroy"]),          # one node: the ordinary way
                (True, "cuda", two, ["destroy"]),         # other cards across nodes: not known to crash, so the ordinary way
                (True, "cpu", two, ["destroy"]),
                (False, "xpu", two, [])]:                 # one process: nothing to leave
            calls = []
            D.is_distributed = lambda d=distributed: d
            D._flag_device = lambda v=device: v
            D.barrier = lambda: calls.append("barrier")
            D.dist.destroy_process_group = lambda: calls.append("destroy")
            out, err = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Out("out", calls), Out("err", calls)
            try:
                D.cleanup(environ=env, leave=lambda code: calls.append(("leave", code)))
            finally:
                sys.stdout, sys.stderr = out, err
            assert calls == want, (distributed, device, env, calls)
    finally:
        D.is_distributed, D._flag_device, D.barrier, D.dist.destroy_process_group = saved

    # the real exit, in a process of its own: code 0, what was written is out, and nothing runs after it
    for device, env, want in [("xpu", two, ["written and not flushed", "barrier"]),
                              ("xpu", one, ["written and not flushed", "destroyed", "came back from cleanup", "AN EXIT HANDLER RAN"])]:
        r = subprocess.run([sys.executable, "-c", LEAVER.format(root=ROOT, device=device, env=env)], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and r.stdout.split("\n")[:-1] == want, (device, env, r.returncode, r.stdout, r.stderr[-800:])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        sys.exit(0)
    test_units()
    test_group()
    test_trainer_check()
    test_leaving()
    print("ALL CHECKS PASSED")
