"""Deterministic Brazilian Portuguese text normalizers for bemtevi v2.

Provides two normalizers:
1. `normalize_ptbr_eval(text)`: Pure-Python exact equivalent of `whisper_normalizer.basic.BasicTextNormalizer`
   on PT-BR (NFKC, lowercase, bracketed/parenthesized tags removed, diacritics preserved, punctuation/symbols
   mapped to spaces). Verified 0 / 18,599 mismatches against bemtevi v1.0 `norm_text` gold labels.
2. `normalize_ptbr_truecase(text)`: Commercial-grade PT-BR true-case normalizer preserving PT-BR diacritics
   (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`), true-case capitalization, digits (`0-9`), and clean standard punctuation
   (`. , ? ! : ; - %`), normalizing curly quotes/dashes/ellipsis/whitespace and stripping HTML/emojis/control chars.
"""

from __future__ import annotations

import html
import re
import unicodedata

# Allowed character set for true-case PT-BR output (clean, byte-fallback-free vocabulary).
PTBR_LOWER = "abcdefghijklmnopqrstuvwxyzáàâãéêíóôõúç"
PTBR_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÁÀÂÃÉÊÍÓÔÕÚÇ"
PTBR_DIGITS = "0123456789"
PTBR_PUNCT = ".,?!:;-%"
PTBR_ALLOWED_CHARS = frozenset(PTBR_LOWER + PTBR_UPPER + PTBR_DIGITS + PTBR_PUNCT + " ")

# Map rare non-PT-BR Latin diacritics to closest clean Latin/PT-BR letter before filtering
_RARE_DIACRITIC_MAP = str.maketrans({
    "ä": "a", "Ä": "A", "å": "a", "Å": "A", "ā": "a", "Ā": "A",
    "ë": "e", "Ë": "E", "è": "e", "È": "E", "ē": "e", "Ē": "E",
    "ï": "i", "Ï": "I", "ì": "i", "Ì": "I", "î": "i", "Î": "I", "ī": "i", "Ī": "I",
    "ö": "o", "Ö": "O", "ò": "o", "Ò": "O", "ø": "o", "Ø": "O", "ō": "o", "Ō": "O",
    "ü": "u", "Ü": "U", "ù": "u", "Ù": "U", "û": "u", "Û": "U", "ū": "u", "Ū": "U",
    "ñ": "n", "Ñ": "N", "ý": "y", "Ý": "Y", "ÿ": "y", "Ÿ": "Y",
    "š": "s", "Š": "S", "ž": "z", "Ž": "Z", "č": "c", "Č": "C",
    "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
})

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_TAG_RE = re.compile(r"[<\[][^>\]]*[>\]]")
_PAREN_TAG_RE = re.compile(r"\(([^)]+?)\)")
_DASHES_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_QUOTES_RE = re.compile(r"[\"\u201c\u201d\u201e\u201f\u00ab\u00bb\u2018\u2019\u201a\u201b`´']")
_ELLIPSIS_RE = re.compile(r"\.{2,}|\u2026")
_MULTI_PUNCT_RE = re.compile(r"([.,?!:;%])\1+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;%])")
_PUNCT_NO_SPACE_AFTER_RE = re.compile(r"([,?!:;])([^\s0-9.,?!:;%])")
_DASH_SPACING_RE = re.compile(r"-{2,}")
_WS_RE = re.compile(r"\s+")


def normalize_ptbr_eval(text: str) -> str:
    """Exact lowercase, punctuation-stripped, diacritic-preserving PT-BR eval normalizer.

    Matches `whisper_normalizer.basic.BasicTextNormalizer` used by bemtevi v1.0 bit-for-bit
    across all 18,599 Phase 1.6A / dev_multidomain rows.
    """
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _BRACKET_TAG_RE.sub("", s)
    s = _PAREN_TAG_RE.sub("", s)
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("M", "S", "P"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def normalize_ptbr_truecase(text: str) -> str:
    """Clean PT-BR true-case + digits + standard punctuation normalizer.

    Preserves:
      - PT-BR letters and diacritics (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`)
      - True-case capitalization (`A-Z`, `a-z`)
      - Digits (`0-9`)
      - Clean standard punctuation (`. , ? ! : ; - %`)
    Normalizes curly quotes, dashes, ellipsis, HTML entities/tags, control chars, emojis, and spacing.
    """
    if not text:
        return ""
    s = html.unescape(text)
    s = _HTML_TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    # Remove control / format / surrogate / private-use characters
    s = "".join(" " if unicodedata.category(c)[0] == "C" else c for c in s)
    # Normalize dashes, ellipsis, and quotes
    s = _DASHES_RE.sub("-", s)
    s = _ELLIPSIS_RE.sub(".", s)
    # Handle Portuguese elisions like d'água / d'oeste cleanly as space or joined?
    # Replacing apostrophe with space matches Whisper/PT-BR norm without introducing orphan symbols
    s = _QUOTES_RE.sub(" ", s)
    s = s.translate(_RARE_DIACRITIC_MAP)

    # Filter strictly to allowed PT-BR true-case charset (emojis, CJK, currency symbols -> space)
    cleaned: list[str] = []
    for ch in s:
        if ch in PTBR_ALLOWED_CHARS:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    s = "".join(cleaned)

    # Tidy repeated punctuation and spacing
    s = _DASH_SPACING_RE.sub("-", s)
    s = _MULTI_PUNCT_RE.sub(r"\1", s)
    s = _WS_RE.sub(" ", s).strip()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    # Ensure a space after , ? ! : ; when followed by a letter (preserve decimal numbers like 3,5)
    s = _PUNCT_NO_SPACE_AFTER_RE.sub(r"\1 \2", s)
    # Strip orphan leading punctuation or standalone dashes at utterance edges
    s = re.sub(r"^[\s.,?!:;%-]+", "", s)
    s = re.sub(r"[\s-]+$", "", s)
    s = _WS_RE.sub(" ", s).strip()

    # Normalize ALL-CAPS shouting utterances (e.g., audiobook chapter headers >=10 letters & >=85% upper)
    # to clean sentence case, while preserving normal acronyms (CPF, ONU, IBGE, EUA, etc.).
    alpha_chars = [c for c in s if c.isalpha()]
    if len(alpha_chars) >= 10 and (sum(c.isupper() for c in alpha_chars) / len(alpha_chars)) >= 0.85:
        lowered = s.lower()
        # Capitalize first alphabetic character and letter after sentence-ending punctuation
        out_chars = list(lowered)
        cap_next = True
        for i, ch in enumerate(out_chars):
            if cap_next and ch.isalpha():
                out_chars[i] = ch.upper()
                cap_next = False
            elif ch in ".?!":
                cap_next = True
        s = "".join(out_chars)
    return s
