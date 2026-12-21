"""Pure UTF-8 character vocabulary, zero-dict deterministic tokenizer, and FNV-1a n-gram hasher.

ZERO external preprocessing dependencies (no regex dictionaries, no pymorphy3, no stanza).
Identical tokenization runs during both training and inference, preserving exact UTF-8 character
offsets for 100.000% lossless round-trip stress insertion.
"""
from __future__ import annotations

from dataclasses import dataclass

ACUTE = "\u0301"
GRAVE = "\u0300"

UK_LOWER = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
UK_UPPER = UK_LOWER.upper()
UK_LETTERS = frozenset(UK_LOWER + UK_UPPER)
VOWELS = frozenset("аеєиіїоуюяАЕЄИІЇОУЮЯ")
APOS_CHARS = frozenset("'’ʼ`´‘ʹ′")

# Standard ASCII + Ukrainian punctuation / digits / Latin (for rare pass-through tokens)
EXTRA_CHARS = (
    " 0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ".,!?;:—–-()«»\"'№%+/\\@#$&*=[]{}<>~^_|…"
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4  # 4..259 = 256 UTF-8 byte fallback tokens
CHAR_OFFSET = 260

_CHAR_LIST = list(dict.fromkeys(list(UK_LOWER) + list(UK_UPPER) + list(EXTRA_CHARS)))
CHAR_TO_ID: dict[str, int] = {ch: CHAR_OFFSET + i for i, ch in enumerate(_CHAR_LIST)}
VOCAB_SIZE = CHAR_OFFSET + len(_CHAR_LIST)

# Default hash bucket sizes (0 is reserved as PAD for n-grams)
DEFAULT_WORD_BUCKETS = 32768
DEFAULT_NGRAM_BUCKETS = 32768
MAX_WORD_CHARS = 32
MAX_NGRAMS_PER_WORD = 48


def fnv1a_32(s: str) -> int:
    """Deterministic 32-bit FNV-1a hash over UTF-8 bytes (portable to C++/Rust/JS)."""
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def canonical_lower(surface: str) -> str:
    """Lowercase and unify Ukrainian apostrophe variants strictly for embedding/hash lookup."""
    out = []
    for ch in surface:
        if ch in APOS_CHARS:
            out.append("'")
        else:
            out.append(ch.lower())
    return "".join(out)


def encode_char(ch: str) -> int:
    if ch in APOS_CHARS:
        ch = "'"
    cid = CHAR_TO_ID.get(ch)
    if cid is not None:
        return cid
    # Byte fallback: first UTF-8 byte (deterministic, never crashes on any Unicode char)
    b = ch.encode("utf-8")
    return BYTE_OFFSET + b[0] if b else UNK_ID


def hash_word_id(surface: str, buckets: int = DEFAULT_WORD_BUCKETS) -> int:
    """1..buckets-1 (0 reserved for non-word / dropped word hash)."""
    norm = canonical_lower(surface)
    if not norm:
        return 0
    return 1 + (fnv1a_32("<" + norm + ">") % (buckets - 1))


def hash_ngram_ids(
    surface: str,
    buckets: int = DEFAULT_NGRAM_BUCKETS,
    min_n: int = 3,
    max_n: int = 5,
    max_ngrams: int = MAX_NGRAMS_PER_WORD,
) -> list[int]:
    """Deterministic character 3..5-gram bucket IDs (1..buckets-1, 0 = PAD)."""
    norm = "<" + canonical_lower(surface) + ">"
    L = len(norm)
    ids: list[int] = []
    for n in range(min_n, max_n + 1):
        if L < n:
            continue
        for i in range(L - n + 1):
            ids.append(1 + (fnv1a_32(norm[i : i + n]) % (buckets - 1)))
            if len(ids) >= max_ngrams:
                return ids
    if not ids:
        ids.append(1 + (fnv1a_32(norm) % (buckets - 1)))
    return ids


@dataclass(slots=True)
class TokenSpan:
    start: int
    end: int
    surface: str
    is_uk_word: bool
    vowel_indices: list[int]
    hyphen_adjacent: bool = False


def tokenize_text(text: str) -> list[TokenSpan]:
    """Pure deterministic zero-regex, zero-dictionary scanner.

    Emits:
      - Ukrainian word tokens: maximal runs of UK_LETTERS joined by internal apostrophes
        (hyphens are emitted as separate '-' punctuation context tokens so compounds like
        «все-таки» and «телеграм-канал» are handled identically at train & inference without
        any external dictionary!).
      - Context tokens: non-whitespace punctuation or non-Ukrainian runs (kept as context for
        the word-level Transformer, never stressed at output).
    """
    n = len(text)
    tokens: list[TokenSpan] = []
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in UK_LETTERS:
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c in UK_LETTERS:
                    i += 1
                elif c in APOS_CHARS and i + 1 < n and text[i + 1] in UK_LETTERS:
                    i += 2
                else:
                    break
            surf = text[start:i]
            vi = [j for j, c in enumerate(surf) if c in VOWELS]
            tokens.append(TokenSpan(start=start, end=i, surface=surf, is_uk_word=True, vowel_indices=vi))
        else:
            start = i
            # Single punctuation char stays its own token (so '-' ',' '!' etc. are clean context);
            # consecutive digits/Latin letters stay grouped as one compact context token.
            if ch.isalnum():
                i += 1
                while i < n and text[i].isalnum() and text[i] not in UK_LETTERS:
                    i += 1
            else:
                i += 1
            surf = text[start:i]
            tokens.append(TokenSpan(start=start, end=i, surface=surf, is_uk_word=False, vowel_indices=[]))

    # Flag Ukrainian word tokens directly touching a hyphen (no space), e.g. «все-таки»
    for idx, tok in enumerate(tokens):
        if not tok.is_uk_word:
            continue
        left_hy = idx > 0 and tokens[idx - 1].surface == "-" and tokens[idx - 1].end == tok.start
        right_hy = idx + 1 < len(tokens) and tokens[idx + 1].surface == "-" and tok.end == tokens[idx + 1].start
        if left_hy or right_hy:
            tok.hyphen_adjacent = True

    return tokens


def strip_stress_marks(text: str) -> str:
    """Remove combining acute/grave accents cleanly."""
    return text.replace(ACUTE, "").replace(GRAVE, "")


def insert_stress_marks(
    text: str,
    stress_positions: list[int],
    mark: str = ACUTE,
    before_vowel: bool = False,
) -> str:
    """Insert stress mark after (default, U+0301) or before each vowel char offset in `text`."""
    if not stress_positions:
        return text
    positions = sorted(set(stress_positions))
    out: list[str] = []
    prev = 0
    for p in positions:
        if p < 0 or p >= len(text):
            continue
        if before_vowel:
            out.append(text[prev:p])
            out.append(mark)
            prev = p
        else:
            out.append(text[prev : p + 1])
            out.append(mark)
            prev = p + 1
    out.append(text[prev:])
    return "".join(out)
