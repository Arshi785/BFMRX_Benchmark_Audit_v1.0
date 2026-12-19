"""
Filename Normalization & Stem-Specificity Auditing.

Documents why uninformative integer/counter stems (e.g., `1.jpg`, `1.png`,
`images3.jpg`) must not automatically assert visual-family membership without
independent visual/hash verification.
"""

from __future__ import annotations

import re

_EXT_RE = re.compile(r"\.[^.]+$")
_ROT_RE = re.compile(r"-rotated\d+")
_COPY_V1_RE = re.compile(r" - Copy( \(\d+\))?")
_PAREN_V1_RE = re.compile(r" \(\d+\)")
_PAREN_ANY_RE = re.compile(r"\s*\(\d+\)")
_COPY_ANY_RE = re.compile(r"\s*-\s*Copy(?:\s*\(\d+\))?", re.IGNORECASE)

_PURE_DIGITS_RE = re.compile(r"^\d+$")
_DIGITS_PAREN_RE = re.compile(r"^\d+\(\d+\)$")
_GENERIC_WORD_RE = re.compile(r"^(images?|img|pic|picture|photo|xray|scan|test|train)[_-]?\d*$", re.IGNORECASE)
_IMG_COUNTER_RE = re.compile(r"^IMG\d+$")


def normalize_stem_v1(filename: str) -> str:
    """Exact reproduction of legacy v1 `get_base_family` stem normalization."""
    name = _EXT_RE.sub("", str(filename))
    name = _ROT_RE.sub("", name)
    name = _COPY_V1_RE.sub("", name)
    name = _PAREN_V1_RE.sub("", name)
    return name.strip()


def normalize_stem_v2(filename: str) -> str:
    """
    Corrected stem normalization removing optional-space `(<digits>)` such as `10(1).jpg`
    as well as `10 (1).jpg`, `-rotated<k>`, and `- Copy`.
    """
    name = _EXT_RE.sub("", str(filename))
    name = _ROT_RE.sub("", name)
    name = _COPY_ANY_RE.sub("", name)
    name = _PAREN_ANY_RE.sub("", name)
    return name.strip()


def has_augmentation_suffix(filename: str) -> bool:
    """Return True if filename carries explicit offline augmentation/copy markers."""
    stem = _EXT_RE.sub("", str(filename))
    return bool(_ROT_RE.search(stem) or _COPY_ANY_RE.search(stem) or _PAREN_ANY_RE.search(stem))


def classify_stem_risk(base_stem: str) -> str:
    """
    Classify normalized stem risk for unintended cross-patient collisions:
      - `generic_numeric`: pure counter integer (`0`, `1`, `98`, ...) -> HIGH collision risk
      - `generic_numeric_paren`: e.g. legacy `10(1)` under v1 regex bug -> HIGH risk
      - `generic_word`: e.g. `images`, `image3`, `Picture1` -> HIGH collision risk
      - `dataset_img_index`: e.g. `IMG0004134` -> sequential archive ID
      - `specific_identifier`: multi-token case/UUID/clinical descriptor -> LOW collision risk
    """
    s = str(base_stem).strip()
    if not s or _PURE_DIGITS_RE.match(s):
        return "generic_numeric"
    if _DIGITS_PAREN_RE.match(s):
        return "generic_numeric_paren"
    if _IMG_COUNTER_RE.match(s):
        return "dataset_img_index"
    if _GENERIC_WORD_RE.match(s):
        return "generic_word"
    return "specific_identifier"
