"""MIT/Apache-style secret sanitizer with typed prefixes + diversity-gated Shannon entropy.

ZERO trufflehog / AGPL patterns. Avoids false-flagging lowercase English strings like
"abcdefghijklmnopqrstuvwxyz" while catching real API keys, tokens, PEM blocks, and JWTs.
"""
from __future__ import annotations

import math
import re
from typing import Tuple

_TYPED_SECRET_RES = (
    re.compile(r"-----BEGIN [A-Z0-9 ]+-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:sk-|ghp_|gho_|github_pat_|hf_|oc_sk_)[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def char_class_count(s: str) -> int:
    lo = any("a" <= c <= "z" for c in s)
    hi = any("A" <= c <= "Z" for c in s)
    di = any("0" <= c <= "9" for c in s)
    sy = any(not c.isalnum() for c in s)
    return int(lo) + int(hi) + int(di) + int(sy)


def is_secret_token(tok: str) -> bool:
    cleaned = tok.strip("\"',;(){}")
    for pat in _TYPED_SECRET_RES:
        if pat.search(cleaned):
            return True
    if len(cleaned) < 20:
        return False
    return char_class_count(cleaned) >= 3 and shannon_entropy(cleaned) >= 4.2


def sanitize_text(text: str) -> Tuple[str, int, int]:
    """Return (redacted_text, secret_hits, pii_hits)."""
    secret_hits = 0
    out_parts = []
    for tok in text.split(" "):
        if is_secret_token(tok):
            secret_hits += 1
            out_parts.append("[REDACTED_SECRET]")
        else:
            out_parts.append(tok)
    redacted = " ".join(out_parts)
    pii_hits = len(_EMAIL_RE.findall(redacted)) + len(_IBAN_RE.findall(redacted))
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _IBAN_RE.sub("[REDACTED_IBAN]", redacted)
    return redacted, secret_hits, pii_hits


def sanitize(text: str) -> Tuple[str, int]:
    redacted, sec, pii = sanitize_text(text)
    return redacted, sec + pii


def count_secrets_and_pii(text: str) -> Tuple[int, int]:
    secrets = sum(len(pat.findall(text)) for pat in _TYPED_SECRET_RES)
    pii = len(_EMAIL_RE.findall(text)) + len(_IBAN_RE.findall(text))
    return secrets, pii
