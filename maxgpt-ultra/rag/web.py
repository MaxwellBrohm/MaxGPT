"""Web-search tool (the model's "internet access").

Returns real-source text for a query via the free DuckDuckGo search library (no API
key). Two quality knobs, both aimed at making the grounding fair + primary-source:

  1. Authoritative domains are preferred. We over-fetch results and re-rank so
     Wikipedia / .gov / .edu / official docs bubble to the top ahead of random
     blogs. DuckDuckGo's relevance order is preserved within each tier, so we only
     ever promote a source that was already relevant to the query.
  2. Optional full-text fetch. With fetch_full, we download the actual page and
     extract its main text instead of using the short search snippet. Worth it for
     the big-context model (ultra, 2048); snippets stay the default for the small
     one (mini, 1024). Fetches run concurrently so latency is ~one page, not k.

Everything degrades gracefully: no library / no network / a dead page -> we fall
back to the snippet, or to [] if search itself is unavailable. Nothing breaks
offline. Note: this only ever returns text excerpted from real web pages. It never
touches an "AI overview" / answer box (DuckDuckGo's .text() returns organic
results only), so the model grounds on sources, it is not handed another AI's
pre-written answer.
"""
from __future__ import annotations

import html as _html
import re
from urllib.parse import urlparse

# Domains we trust as primary / authoritative. A result whose host equals one of
# these (or is a subdomain of it), or sits on a .gov/.edu/.mil/.int TLD, is ranked
# ahead of general web results.
_AUTH_DOMAINS = (
    "wikipedia.org", "britannica.com", "nature.com", "science.org",
    "ncbi.nlm.nih.gov", "nih.gov", "who.int", "nasa.gov", "noaa.gov", "usgs.gov",
    "arxiv.org", "stackoverflow.com", "python.org", "docs.python.org",
    "developer.mozilla.org", "pytorch.org", "numpy.org", "wolframalpha.com",
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
)
_AUTH_TLDS = (".gov", ".edu", ".mil", ".int")


def _href(r: dict) -> str:
    return r.get("href") or r.get("link") or r.get("url") or ""


def _domain(url: str) -> str:
    try:
        net = urlparse(url).netloc.lower()
        return net[4:] if net.startswith("www.") else net
    except Exception:
        return ""


def _auth_rank(url: str) -> int:
    """0 = authoritative, 1 = normal, 2 = unknown host. Lower sorts first."""
    d = _domain(url)
    if not d:
        return 2
    if any(d == a or d.endswith("." + a) for a in _AUTH_DOMAINS):
        return 0
    if any(d.endswith(t) for t in _AUTH_TLDS):
        return 0
    return 1


def _html_to_text(raw: str, max_chars: int) -> str:
    """Strip HTML to readable main text (best-effort). bs4 if present, regex fallback."""
    raw = raw[:3_000_000]   # bound parse cost on huge pages
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer",
                         "nav", "aside", "form", "svg"]):
            tag.decompose()
        text = soup.get_text(" ")
    except ImportError:
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = _html.unescape(text)
    return " ".join(text.split())[:max_chars]


def _fetch_text(url: str, max_chars: int, timeout: float = 6.0) -> str:
    """Download a page and return its main text. Empty string on any failure."""
    if not url:
        return ""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MaxGPT-RAG/1.0)"}
    try:
        try:
            import requests
            resp = requests.get(url, timeout=timeout, headers=headers)
            resp.raise_for_status()
            raw = resp.text
        except ImportError:
            import urllib.request
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (RAG fetch)
                raw = r.read().decode("utf-8", "ignore")
    except Exception:
        return ""
    return _html_to_text(raw, max_chars)


def shape_results(raw: list, k: int, per_source_chars: int = 600) -> list[dict]:
    """The search library's raw results as the k the model is shown: trusted sources first (the
    search engine's own order inside each tier), results without text left out, each one
    {title, url, domain, text} with the text cut to per_source_chars."""
    ranked = sorted(raw, key=lambda r: _auth_rank(_href(r)))    # stable sort
    out: list[dict] = []
    for r in ranked:
        text = " ".join((r.get("body") or "").split())[:per_source_chars].strip()
        if not text:
            continue
        # some engines hand back several results' titles run together: keep the first 100 characters
        out.append({"title": " ".join((r.get("title") or "").split())[:100].strip(), "url": _href(r),
                    "domain": _domain(_href(r)), "text": text})
        if len(out) == k:
            break
    return out


# The free search service refuses some requests: on 12/11/2026 its default route answered "no
# results" for 14 of 50 plain questions, and the same questions worked a minute later or through
# another engine. So a search is tried on each of these in turn until one answers.
BACKENDS = ("auto", "yahoo", "auto")


def _ask(query: str, n: int, backend: str, timeout: float) -> list:
    try:
        from ddgs import DDGS                        # pip install ddgs
    except ImportError:
        try:
            from duckduckgo_search import DDGS       # the library's older name
        except ImportError:
            raise RuntimeError("the ddgs search library is not installed") from None
    with DDGS(timeout=timeout) as ddgs:
        return list(ddgs.text(query, max_results=n, backend=backend))


def raw_search(query: str, n: int = 10, timeout: float = 8.0, backends=BACKENDS, ask=_ask) -> list:
    """The search library's own results for `query`, from the first backend that returns any.
    Raises the last error when every backend failed; [] when they all ran and found nothing."""
    error = None
    for backend in backends:
        try:
            raw = ask(query, n, backend, timeout)
        except Exception as e:
            error, raw = e, []
        if raw:
            return raw
    if error is not None:
        raise error
    return []


def search(query: str, k: int = 3, fetch_full: bool = False, per_source_chars: int = 600,
           timeout: float = 8.0, ask=_ask) -> list[dict]:
    """Search the web: up to k results as {title, url, domain, text}, most trusted first.

    text is the search engine's snippet, or with fetch_full the page's own text (the snippet when
    the page cannot be read). Raises when the search cannot be made: no library, no network, the
    service refusing. An empty list means the search ran and found nothing.
    """
    out = shape_results(raw_search(query, max(k * 3, 10), timeout, ask=ask), k, per_source_chars)
    if fetch_full and out:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(len(out), 5)) as ex:
            pages = list(ex.map(lambda r: _fetch_text(r["url"], per_source_chars), out))
        for r, page in zip(out, pages):
            if page:
                r["text"] = page
    return out


def web_search(query: str, k: int = 3, fetch_full: bool = False,
               per_source_chars: int = 1500) -> list[tuple[str, str]]:
    """Up to k (domain, text) pairs, most trusted first; [] when the search cannot be made."""
    try:
        return [(r["domain"], r["text"]) for r in search(query, k, fetch_full, per_source_chars)]
    except Exception:
        return []
