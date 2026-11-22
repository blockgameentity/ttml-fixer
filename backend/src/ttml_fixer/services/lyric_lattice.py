"""Canonical lyric token lattice used before forced alignment.

Display text is preserved exactly while the aligner receives one or more
pronunciation paths. This prevents abbreviations and shorthand from becoming
opaque single tokens without inventing visible lyric words.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

TOKEN_STATES = {
    "sung", "probably_sung", "uncertain", "unsung", "provider_only", "asr_only",
}

VOCAL_LAYERS = {
    "lead", "backing", "vocalist_a", "vocalist_b", "ensemble", "unknown",
}

# Conservative expansions. Context or acoustic evidence must select the path;
# these are candidates, not unconditional rewrites.
SHORTHAND_PATHS: dict[str, tuple[str, ...]] = {
    "idk": ("eye dee kay", "i don't know"),
    "tbh": ("tee bee aitch", "to be honest"),
    "rn": ("are en", "right now"),
    "lol": ("el oh el", "lol"),
    "imo": ("eye em oh", "in my opinion"),
    "omg": ("oh em gee", "oh my god"),
}

PRONUNCIATION_VARIANTS: dict[str, tuple[str, ...]] = {
    "im": ("i am",),
    "i'm": ("i am",),
    "ive": ("i have",),
    "i've": ("i have",),
    "youre": ("you are",),
    "you're": ("you are",),
    "were": ("we are",),
    "we're": ("we are",),
    "theyre": ("they are",),
    "they're": ("they are",),
    "dont": ("do not",),
    "don't": ("do not",),
    "cant": ("cannot", "can not"),
    "can't": ("cannot", "can not"),
    "gonna": ("going to",),
    "wanna": ("want to",),
    "gotta": ("got to",),
    "ima": ("i am going to",),
    "i’ma": ("i am going to",),
}

_NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}


@dataclass(frozen=True)
class PronunciationPath:
    text: str
    kind: str = "literal"
    tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.tokens:
            object.__setattr__(self, "tokens", tuple(self.text.split()))


@dataclass
class LyricToken:
    display: str
    normalized: str
    paths: list[PronunciationPath] = field(default_factory=list)
    state: str = "sung"
    source: str | None = None
    selected_path: PronunciationPath | None = None
    vocal_layer: str = "lead"
    kind: str = "lyric"
    provider: str | None = None

    def __post_init__(self) -> None:
        if self.state not in TOKEN_STATES:
            raise ValueError(f"unknown lyric token state: {self.state}")
        if self.vocal_layer not in VOCAL_LAYERS:
            raise ValueError(f"unknown vocal layer: {self.vocal_layer}")


def normalize_token(token: str) -> str:
    folded = unicodedata.normalize("NFKD", token)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.sub(r"[^\w']+", "", folded.casefold(), flags=re.UNICODE)


def _paths_for(token: str) -> list[PronunciationPath]:
    normalized = normalize_token(token)
    paths = [PronunciationPath(token, "literal")]
    expansions = SHORTHAND_PATHS.get(normalized, ()) + PRONUNCIATION_VARIANTS.get(normalized, ())
    if normalized in _NUMBER_WORDS:
        expansions += (_NUMBER_WORDS[normalized],)
    for expansion in expansions:
        if expansion.casefold() != token.casefold():
            kind = "shorthand_expansion" if normalized in SHORTHAND_PATHS else "pronunciation_variant"
            paths.append(PronunciationPath(expansion, kind))
    # Letter-name candidates cover dotted/capitalized initialisms without
    # expanding ordinary words or artist names.
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}[A-Za-z]?\.?", token):
        letters = " ".join(c for c in token if c.isalpha())
        if letters:
            paths.append(PronunciationPath(letters, "letter_names"))
    return paths


def pronunciation_variants(token: str) -> tuple[PronunciationPath, ...]:
    """Return conservative spoken alternatives while preserving display text."""
    return tuple(_paths_for(token))


def select_pronunciation_path(
    token: LyricToken,
    *,
    transcript_words: list[str] | None = None,
    prefer_expansion: bool = False,
) -> PronunciationPath:
    """Select a path using nearby ASR evidence, never by rewriting display text."""
    paths = token.paths or [PronunciationPath(token.display)]
    if transcript_words:
        heard = [normalize_token(word) for word in transcript_words]
        for path in paths[1:]:
            wanted = [normalize_token(word) for word in path.tokens]
            for start in range(max(0, len(heard) - len(wanted) + 1)):
                if heard[start:start + len(wanted)] == wanted:
                    return path
    if prefer_expansion and len(paths) > 1:
        return paths[1]
    return paths[0]


def canonical_alignment_words(tokens: list[LyricToken]) -> list[str]:
    """Return the pronunciation path currently selected for alignment.

    The lattice is conservative: display tokens remain authoritative, while the
    aligner may receive a multi-word pronunciation for shorthand or initialisms.
    Callers can later map timing/provenance back to the single display token.
    """
    words: list[str] = []
    for token in tokens:
        path = token.selected_path or (token.paths[0] if token.paths else PronunciationPath(token.display))
        words.extend(path.tokens or (path.text,))
    return words


def build_lattice(text: str, *, source: str | None = None) -> list[LyricToken]:
    """Tokenize text while retaining display tokens and candidate paths."""
    tokens: list[LyricToken] = []
    for token in text.split():
        stripped = token.strip("()[]{}")
        kind = "lyric"
        state = "sung"
        layer = "lead"
        if token.startswith("[") and token.endswith("]"):
            kind = "stage_direction"
            state = "unsung"
        elif token.startswith("(") and token.endswith(")"):
            kind = "backing_vocal"
            layer = "backing"
        tokens.append(
            LyricToken(
                display=token,
                normalized=normalize_token(stripped or token),
                paths=_paths_for(stripped or token),
                state=state,
                source=source,
                vocal_layer=layer,
                kind=kind,
            )
        )
    return tokens


@dataclass(frozen=True)
class AlignmentPlan:
    """Many-to-one display-token to spoken-word mapping for the aligner."""

    display_index: int
    display: str
    path: PronunciationPath


def build_alignment_plan(
    tokens: list[LyricToken],
    *,
    transcript_words: list[str] | None = None,
    prefer_expansions: bool = True,
) -> list[AlignmentPlan]:
    return [
        AlignmentPlan(
            display_index=index,
            display=token.display,
            path=select_pronunciation_path(
                token,
                transcript_words=transcript_words,
                prefer_expansion=prefer_expansions,
            ),
        )
        for index, token in enumerate(tokens)
    ]


def alignment_words_for_plan(plan: list[AlignmentPlan]) -> list[str]:
    words: list[str] = []
    for item in plan:
        words.extend(item.path.tokens or (item.path.text,))
    return words


def collapse_alignment_timings(
    timings: list[dict],
    plan: list[AlignmentPlan],
) -> list[dict]:
    """Collapse expanded pronunciation timings back to display-token spans."""
    expected = sum(len(item.path.tokens or (item.path.text,)) for item in plan)
    if len(timings) != expected:
        return timings
    out: list[dict] = []
    cursor = 0
    for item in plan:
        count = len(item.path.tokens or (item.path.text,))
        rows = timings[cursor:cursor + count]
        cursor += count
        merged = dict(rows[0])
        merged["word"] = item.display
        merged["start_ms"] = min(row["start_ms"] for row in rows)
        merged["end_ms"] = max(row["end_ms"] for row in rows)
        merged["pronunciation_path"] = item.path.text
        merged["pronunciation_kind"] = item.path.kind
        merged["pronunciation_tokens"] = list(item.path.tokens)
        out.append(merged)
    return out


def mark_states(
    tokens: list[LyricToken],
    *,
    unsung: set[int] | None = None,
    provider_only: set[int] | None = None,
    asr_only: set[int] | None = None,
) -> list[LyricToken]:
    """Return a copy with explicit conservative provenance states."""
    unsung = unsung or set()
    provider_only = provider_only or set()
    asr_only = asr_only or set()
    out: list[LyricToken] = []
    for i, token in enumerate(tokens):
        state = token.state
        if i in unsung:
            state = "unsung"
        elif i in provider_only:
            state = "provider_only"
        elif i in asr_only:
            state = "asr_only"
        out.append(
            LyricToken(
                token.display,
                token.normalized,
                list(token.paths),
                state,
                token.source,
                token.selected_path,
                token.vocal_layer,
                token.kind,
                token.provider,
            )
        )
    return out
