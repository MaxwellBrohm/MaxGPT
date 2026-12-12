"""Exact arithmetic for the chat app: find the sums in a message and work them out.

The chat models get plain arithmetic wrong about half the time, so the app does the sum and hands
the model the result. Only arithmetic that is written out is handled: numbers joined by + - * / ^,
the words for those (times, plus, minus, divided by, squared, to the power of), "N% of M" and
square roots. A word problem is left to the model. Nothing here calls eval().

    find_sums("What is 348 times 27?")[0].plain   ->  "348 * 27 = 9396"      (for the prompt)
    find_sums("What is 348 times 27?")[0].shown   ->  "348 × 27 = 9,396"     (for the screen)

"-" and "/" also write dates, ranges and "24/7", so a sum that uses only those two counts only when
it is the whole message ("What is 100 - 37?"). Every other operator counts anywhere in a message.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

MAX_SUMS = 3          # at most this many sums are taken from one message
MAX_DIGITS = 30       # a whole-number result longer than this is not shown
MAX_POWER_BITS = 256  # a power whose result would need more bits than this is not worked out

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_TOK = rf"(?:{_NUM}|[×÷*+−\-/^()√§])"
_EXPR = re.compile(rf"{_TOK}(?:\s*{_TOK})*")
_TOKENS = re.compile(_TOK)
_CUE = r"(?:what\s+is|what's|whats|calculate|compute|solve|evaluate|work\s+out|how\s+much\s+is)"
_AMBIGUOUS = set("-/")
_BINARY = set("×÷*+−-/^§")

# words -> symbols. "−" (a true minus sign) and "×" "÷" mark operators that were spelled out or typed
# as such, which is what tells "100 minus 37" from the date-like "100-37".
_WORDS = [
    (re.compile(r"\*\*"), "^"),
    (re.compile(r"\bmultiplied\s+by\b|\btimes\b"), "×"),
    (re.compile(r"\bdivided\s+by\b"), "÷"),
    (re.compile(r"\bplus\b"), "+"),
    (re.compile(r"\bminus\b"), "−"),
    (re.compile(r"\b(?:raised\s+)?to\s+the\s+power\s+of\b"), "^"),
    (re.compile(r"\bsquared\b"), "^2"),
    (re.compile(r"\bcubed\b"), "^3"),
    (re.compile(r"\b(?:the\s+)?square\s+root\s+of\b|\bsqrt\b(?:\s+of\b)?"), "√"),
    (re.compile(r"(?<=\d)\s*(?:%|\bpercent\b)\s*of\b"), "§"),
    (re.compile(r"(?<=\d)\s+x\s+(?=\d)"), " × "),
    (re.compile("[\u2013\u2014]"), "-"),       # en and em dashes typed for a minus
]
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


@dataclass(frozen=True)
class Sum:
    plain: str    # "348 * 27 = 9396": what the model is shown
    shown: str    # "348 × 27 = 9,396": what the person is shown


class _NoSum(Exception):
    pass


# ---- the expression as a small tree: ("num", text) ("neg", x) ("paren", x) ("sqrt", x) ("bin", op, a, b)

class _Parser:
    def __init__(self, tokens: list[str]):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise _NoSum
        return node

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-", "−"):
            op = "+" if self.take() == "+" else "-"
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("×", "*", "÷", "/", "§"):
            tok = self.take()
            op = "*" if tok in "×*" else "/" if tok in "÷/" else "%"
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() in ("-", "−"):
            self.take()
            return ("neg", self.unary())
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.take()
            return ("bin", "^", base, self.unary())     # right to left: 2^3^2 is 2^(3^2)
        return base

    def atom(self):
        tok = self.take()
        if tok is None:
            raise _NoSum
        if tok == "(":
            node = self.expr()
            if self.take() != ")":
                raise _NoSum
            return ("paren", node)
        if tok == "√":
            return ("sqrt", self.atom())
        if tok[0].isdigit() or tok[0] == ".":
            return ("num", tok)
        raise _NoSum


def _is_sum(node) -> bool:
    """A bare number, however wrapped, is not a sum."""
    kind = node[0]
    if kind in ("bin", "sqrt"):
        return True
    if kind in ("neg", "paren"):
        return _is_sum(node[1])
    return False


def _value(node):
    """Fraction while the result is exact, float once it is not."""
    kind = node[0]
    if kind == "num":
        return Fraction(node[1])
    if kind == "neg":
        return -_value(node[1])
    if kind == "paren":
        return _value(node[1])
    if kind == "sqrt":
        x = _value(node[1])
        if x < 0:
            raise _NoSum
        if isinstance(x, Fraction):
            n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
            if n * n == x.numerator and d * d == x.denominator:
                return Fraction(n, d)
        return math.sqrt(x)
    _, op, left, right = node
    a, b = _value(left), _value(right)
    try:
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
        if op == "%":
            return a / 100 * b
        return _power(a, b)
    except (ZeroDivisionError, OverflowError, ValueError):
        raise _NoSum from None


def _power(a, b):
    if isinstance(a, Fraction) and isinstance(b, Fraction) and b.denominator == 1:
        e = b.numerator
        size = max(abs(a.numerator), a.denominator).bit_length()
        if abs(e) * size > MAX_POWER_BITS and a not in (0, 1, -1):
            raise _NoSum
        return a ** e                      # exact; 0 to a negative power raises ZeroDivisionError
    if a < 0:
        raise _NoSum                       # a root of a negative number
    out = float(a) ** float(b)
    if not math.isfinite(out):
        raise _NoSum
    return out


def _commas(digits: str) -> str:
    whole, dot, frac = digits.partition(".")
    return f"{int(whole):,}" + dot + frac if whole.isdigit() else digits


def _result(v) -> tuple[str, bool]:
    """The value as digits, and whether those digits are exact."""
    if isinstance(v, Fraction):
        if v.denominator == 1:
            if len(str(abs(v.numerator))) > MAX_DIGITS:
                raise _NoSum
            return str(v.numerator), True
        d, twos, fives = v.denominator, 0, 0
        while d % 2 == 0:
            d //= 2
            twos += 1
        while d % 5 == 0:
            d //= 5
            fives += 1
        places = max(twos, fives)
        if d == 1 and places <= 12:        # the decimal ends: write all of it
            scaled = abs(v.numerator) * 10 ** places // v.denominator
            if len(str(scaled)) > MAX_DIGITS:
                raise _NoSum
            text = str(scaled).rjust(places + 1, "0")
            return ("-" if v < 0 else "") + text[:-places] + "." + text[-places:], True
        v = float(v)
    if not math.isfinite(v):
        raise _NoSum
    if v != 0 and (abs(v) >= 1e15 or abs(v) < 1e-6):
        return f"{v:.6g}", False
    text = f"{v:.6f}".rstrip("0").rstrip(".")
    return ("0" if text in ("-0", "") else text), False


def _plain(node) -> str:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "neg":
        return "-" + _plain(node[1])
    if kind == "paren":
        return "(" + _plain(node[1]) + ")"
    if kind == "sqrt":
        inner = node[1][1] if node[1][0] == "paren" else node[1]
        return "sqrt(" + _plain(inner) + ")"
    _, op, a, b = node
    if op == "^":
        return _plain(a) + "^" + _plain(b)
    if op == "%":
        return _plain(a) + "% of " + _plain(b)
    return f"{_plain(a)} {op} {_plain(b)}"


def _shown(node) -> str:
    kind = node[0]
    if kind == "num":
        return _commas(node[1])
    if kind == "neg":
        return "−" + _shown(node[1])
    if kind == "paren":
        return "(" + _shown(node[1]) + ")"
    if kind == "sqrt":
        inner = _shown(node[1])
        return "√" + (inner if node[1][0] in ("num", "paren") else "(" + inner + ")")
    _, op, a, b = node
    if op == "^":
        return _shown(a) + "^" + _shown(b)
    if op == "%":
        return _shown(a) + "% of " + _shown(b)
    return f"{_shown(a)} {({'*': '×', '/': '÷', '-': '−'}).get(op, op)} {_shown(b)}"


def _parse(tokens: list[str]):
    """The tree for these tokens, giving up a stray bracket at either end ("(what is 5 + 3)")."""
    for _ in range(4):
        try:
            return _Parser(tokens).parse()
        except _NoSum:
            if tokens and tokens[-1] == ")":
                tokens = tokens[:-1]
            elif tokens and tokens[0] == "(":
                tokens = tokens[1:]
            else:
                break
    raise _NoSum


def find_sums(message: str) -> list[Sum]:
    """Every sum written out in `message`, worked out, in the order they appear (at most MAX_SUMS)."""
    text = _THOUSANDS.sub("", message.lower())
    for pattern, symbol in _WORDS:
        text = pattern.sub(symbol, text)
    out: list[Sum] = []
    for m in _EXPR.finditer(text):
        tokens = _TOKENS.findall(m.group(0))
        while tokens and (tokens[-1] in _BINARY or tokens[-1] in "(√"):
            tokens.pop()
        if not tokens:
            continue
        if not (set(tokens) & (_BINARY | {"√"})) - _AMBIGUOUS:
            # only "-" and "/": a sum when it is the whole message, a date or a range otherwise
            before, after = text[:m.start()].strip(" ,:"), text[m.end():]
            if not (re.fullmatch(rf"{_CUE}?", before) and re.fullmatch(r"[\s=?.!]*", after)):
                continue
        try:
            node = _parse(tokens)
            if not _is_sum(node):
                continue
            digits, exact = _result(_value(node))
        except _NoSum:
            continue
        sign = "=" if exact else "≈"
        shown_digits = ("−" + _commas(digits[1:])) if digits.startswith("-") else _commas(digits)
        out.append(Sum(plain=f"{_plain(node)} {sign} {digits}", shown=f"{_shown(node)} {sign} {shown_digits}"))
        if len(out) == MAX_SUMS:
            break
    return out
