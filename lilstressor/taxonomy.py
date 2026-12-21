"""Taxonomies for stress kinds, loss weights, and train-time-only UD morphology heads."""
from __future__ import annotations

KINDS = (
    "no_vowel",
    "mono",
    "unambig",
    "double_norm",
    "gram_homograph",
    "lex_homograph",
    "oov",
)
KIND_TO_ID = {k: i for i, k in enumerate(KINDS)}

# Per-kind stress loss weights: upweight homographs & OOV so gradients aren't drowned
# by easy unambiguous words or monosyllables.
DEFAULT_KIND_WEIGHTS: dict[str, float] = {
    "no_vowel": 0.1,
    "mono": 0.25,
    "unambig": 1.0,
    "double_norm": 1.0,
    "oov": 2.0,
    "gram_homograph": 4.0,
    "lex_homograph": 6.0,
}

# Stanza Ukrainian UD morphology vocabularies for Part 2 (TRAIN-TIME ONLY auxiliary head).
# Index 0 is reserved for NONE / IGNORE (-100 in cross-entropy).
MORPH_SPECS: dict[str, tuple[str, ...]] = {
    "pos": (
        "NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "DET",
        "NUM", "ADP", "CCONJ", "SCONJ", "PART", "INTJ", "SYM", "X", "PUNCT",
    ),
    "case": ("Nom", "Gen", "Dat", "Acc", "Ins", "Loc", "Voc"),
    "num": ("Sing", "Plur", "Ptan"),
    "gen": ("Masc", "Fem", "Neut"),
    "anim": ("Anim", "Inan"),
    "aspect": ("Imp", "Perf"),
    "vform": ("Fin", "Inf", "Part", "Conv"),
}

MORPH_KEYS = tuple(MORPH_SPECS.keys())
MORPH_TO_ID: dict[str, dict[str, int]] = {
    k: {v: i for i, v in enumerate(vals)} for k, vals in MORPH_SPECS.items()
}
MORPH_IGNORE_INDEX = -100


def encode_morph(morph: dict | None) -> list[int]:
    """Encode a word's Stanza morph dict to 7 integer targets (or -100 if absent/unknown)."""
    if not morph:
        return [MORPH_IGNORE_INDEX] * len(MORPH_KEYS)
    out = []
    for k in MORPH_KEYS:
        val = morph.get(k)
        out.append(MORPH_TO_ID[k].get(val, MORPH_IGNORE_INDEX) if val else MORPH_IGNORE_INDEX)
    return out
