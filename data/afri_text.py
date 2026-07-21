"""Language-keyed text normalisation for the AfriVoices unified CTC pipeline.

Shared by 00_build_charset.py (vocab) and 01_extract_features.py (labels).

Two strategies, chosen per language (ISO-639-3):
  1. FOLD  (som, swa): drop diacritics (NFKD + strip combining) and keep only ASCII [a-z'] + space.
  2. KEEP-MARKS (kik, luo, kln, mas): lowercase + NFC, keep Latin-script letters and combining marksi
     (so Kikuyu i-tilde / u-tilde, Maasai open-e / open-o / eng, and any tone marks SURVIVE)
Strip punctuation, digits, symbols, emoji and invisibles.

"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Curly / modifier apostrophes -> ASCII '
_APOS_VARIANTS = "\u02bc\u02bb\u0060\u00b4\u2019\u2018"
# Zero-width joiners/spaces, BOM, U+FFFD replacement char -> deleted (not spaced,
# so they don't split a word like wax<zwsp>ba).
_INVISIBLE = "\u200b\u200c\u200d\ufeff\ufffd"
_TRANS: dict[int, str | None] = {ord(c): "'" for c in _APOS_VARIANTS}
_TRANS.update({ord(c): None for c in _INVISIBLE})

_ASCII_ALLOWED = frozenset("abcdefghijklmnopqrstuvwxyz' ")
_WS = re.compile(r"\s+")

# Tokens appended to every vocab.json (space is represented by the word-delim).
SPECIAL_TOKENS = ("|", "<unk>", "<pad>")


@dataclass(frozen=True)
class LangCfg:
    fold_diacritics: bool
    allowed: frozenset | None   # None -> keep all Latin letters + combining marks
    prefold: dict | None = None  # str.translate map applied before the allowed filter


# Inventories below were locked AFTER inspecting the per-language charset reports.
_KIK_ALLOWED = _ASCII_ALLOWED | frozenset("ĩũ")
LANGS: dict[str, LangCfg] = {
    "som": LangCfg(fold_diacritics=True,  allowed=_ASCII_ALLOWED),
    "swa": LangCfg(fold_diacritics=True,  allowed=_ASCII_ALLOWED),
    "luo": LangCfg(fold_diacritics=True,  allowed=_ASCII_ALLOWED),
    "kln": LangCfg(fold_diacritics=True,  allowed=_ASCII_ALLOWED),
    "mas": LangCfg(fold_diacritics=True,  allowed=_ASCII_ALLOWED),
    "kik": LangCfg(fold_diacritics=False, allowed=_KIK_ALLOWED,
                   prefold={ord("ī"): "ĩ", ord("ū"): "ũ"}),
}


def fold_styled_latin(text: str) -> str:
    """Per-char NFKC fold of mathematical/styled Latin to ASCII, accepted only
    when the result is a single ASCII alphanumeric. Leaves accented letters,
    digits, apostrophes and punctuation untouched."""
    out = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
            continue
        f = unicodedata.normalize("NFKC", ch)
        out.append(f if (len(f) == 1 and f.isascii() and f.isalnum()) else ch)
    return "".join(out)


def _latinish(ch: str) -> bool:
    """Latin-script letter or a combining diacritic. Covers Basic Latin,
    Latin-1 Supplement, Latin Extended-A/B, IPA Extensions (open-e/open-o),
    Latin Extended Additional, and the Combining Diacritical Marks block.
    Non-Latin letters (Cyrillic/Arabic/CJK paste junk) are rejected so they
    cannot inflate the head."""
    o = ord(ch)
    return ((0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A)        # A-Z a-z
            or (0x00C0 <= o <= 0x024F)                         # Latin-1 Supp + Ext-A/B
            or (0x0250 <= o <= 0x02AF)                         # IPA Extensions
            or (0x1E00 <= o <= 0x1EFF)                         # Latin Extended Additional
            or (0x0300 <= o <= 0x036F))                        # Combining marks


def standardise(text: str, lang: str) -> str:
    """Normalise `text` for language `lang` (ISO-639-3). See module docstring."""
    cfg = LANGS.get(lang)
    if cfg is None:
        raise KeyError(f"unknown language {lang!r}; known: {sorted(LANGS)}")
    text = fold_styled_latin(text)
    text = text.translate(_TRANS)               # apostrophes -> ', invisibles deleted
    if cfg.fold_diacritics:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))
    else:
        text = unicodedata.normalize("NFC", text)
    text = text.lower()
    if cfg.prefold:
        text = text.translate(cfg.prefold)   # e.g. kik macron variants ī/ū -> ĩ/ũ
    if cfg.allowed is not None:
        text = "".join(c if c in cfg.allowed else " " for c in text)
    else:
        text = "".join(
            c if (c == "'" or c == " "
                  or (_latinish(c) and unicodedata.category(c)[0] in "LM"))
            else " "
            for c in text)
    return _WS.sub(" ", text).strip()


def classify(ch: str) -> str:
    """Short tag for charset reports / inspection."""
    if ch == "'":
        return "apostrophe"
    if ch == " ":
        return "space"
    cat = unicodedata.category(ch)
    if cat[0] == "M":
        return "combining-mark"
    if cat[0] == "L":
        if ch.isascii():
            return "ascii-letter"
        return "latin-letter" if _latinish(ch) else "non-latin-letter(JUNK?)"
    return "OTHER(JUNK?)"
