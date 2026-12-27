from __future__ import annotations

import gzip
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from time import monotonic

from imagesearch import qdrant, text_query

REFRESH_SECONDS = 300
_cache = {}
_locks = defaultdict(Lock)

EXACT, STEM, PLURAL, TYPO, RELATED = 0.95, 0.9, 0.8, 0.75, 0.7
WORDS_FILE = Path(__file__).with_name("arabic_words.txt.gz")
_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")
_SUFFIXES = ("يات", "ات", "ين", "يه", "ه")
_WEAK = "اوي"
_SOUND_ALIKE = ("تثط", "سصث", "دذضظ", "حه")
_PLURALS = tuple((re.compile(pattern), forms) for pattern, forms in (
    (r"(..)و(.)", (r"\1\2",)),
    (r"ا(.)(.)ا(.)", (r"\1\2\3",)),
    (r"ا(.)[وي]ا(.)", (r"\1ا\2",)),
    (r"(..)ا[ئي](.)", (r"\1ا\2", r"\1و\2", r"\1ي\2")),
    (r"(.)وا(.)(.)", (r"\1ا\2\3", r"\1و\2\3", r"\1\2ا\3")),
    (r"(..)ا(..)", (r"\1\2",)),
    (r"(..)ا(.)ي(.)", (r"\1\2ا\3", r"\1\2و\3", r"\1\2ي\3", r"\1\2\3ون")),
    (r"(..)(.)ان", (r"\1ا\2", r"\1و\2", r"\1ي\2")),
    (r"ا(..)(.)ه", (r"\1ا\2", r"\1و\2", r"\1ي\2")),
    (r"ا(..)يه", (r"\1اء",)),
))


def tokens(value: str) -> list[str]:
    return text_query.words(value.replace("ة", "ه"))


def is_arabic(word: str) -> bool:
    return all("ء" <= letter <= "ي" for letter in word)


@lru_cache(maxsize=1)
def _arabic_words() -> frozenset[str]:
    return frozenset(gzip.decompress(WORDS_FILE.read_bytes()).decode().split())


def is_known(word: str) -> bool:
    return not is_arabic(word) or word in _arabic_words()


@lru_cache(maxsize=8192)
def bases(word: str) -> frozenset[str]:
    prefix = next((p for p in _PREFIXES if word.startswith(p) and len(word) - len(p) >= 3), "")
    if prefix:
        return frozenset({word, word[len(prefix):]})
    if word.startswith("و") and len(word) >= 5 and not is_known(word):
        return frozenset({word, word[1:]})
    return frozenset({word})


@lru_cache(maxsize=8192)
def stems(word: str) -> frozenset[str]:
    if not is_arabic(word):
        return frozenset({word, word[:-1]} if len(word) > 3 and word.endswith("s") else {word})
    found = set(bases(word))
    for base in bases(word):
        suffix = next((s for s in _SUFFIXES if base.endswith(s) and len(base) - len(s) >= 3), "")
        if suffix:
            found.add(base[:-len(suffix)])
    return frozenset(found)


@lru_cache(maxsize=8192)
def singulars(word: str) -> frozenset[str]:
    if not is_arabic(word):
        return frozenset()
    return frozenset(
        match.expand(form)
        for base in bases(word) for pattern, forms in _PLURALS
        if (match := pattern.fullmatch(base)) for form in forms
    )


def _sound_alike(left: str, right: str) -> bool:
    return any(left in group and right in group for group in _SOUND_ALIKE)


def is_misspelling(left: str, right: str) -> bool:
    if left == right or abs(len(left) - len(right)) > 1 or min(len(left), len(right)) < 3:
        return False
    if left[0] != right[0] and not _sound_alike(left[0], right[0]):
        return False
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    a, b = left[start:], right[start:]
    if a[1:] == b or a == b[1:]:
        return (a if len(a) > len(b) else b)[0] in _WEAK
    if len(left) != len(right) or len(left) < 4:
        return False
    return (a[:2] == b[:2][::-1] and a[2:] == b[2:]) or (a[1:] == b[1:] and _sound_alike(a[0], b[0]))


class Lexicon:
    def __init__(self, titles: list[str], extras: list[str] | None = None):
        self.first_words = [next(iter(tokens(title)), "") for title in titles]
        self.titles = defaultdict(set)
        self.extras = defaultdict(set)
        for index, texts in ((self.titles, titles), (self.extras, extras or [])):
            for position, text in enumerate(texts):
                for word in tokens(text):
                    index[word].add(position)
        self.words = set(self.titles) | set(self.extras)
        self.stems = defaultdict(set)
        self.singulars = defaultdict(set)
        for word in self.words:
            for stem in stems(word):
                self.stems[stem].add(word)
            for singular in singulars(word):
                self.singulars[singular].add(word)

    def _forms(self, word: str) -> dict[str, float]:
        found = {}
        for singular in singulars(word):
            found.update(dict.fromkeys(self.stems.get(singular, ()), PLURAL))
        for stem in stems(word):
            found.update(dict.fromkeys(self.singulars.get(stem, ()), PLURAL))
        for stem in stems(word):
            found.update(dict.fromkeys(self.stems.get(stem, ()), STEM))
        if word in self.words:
            found[word] = EXACT
        return found

    def _corrections(self, word: str) -> set[str]:
        known = any(map(is_known, bases(word)))
        for query, index in ((word, {other: {other} for other in self.words}), (min(stems(word), key=len), self.stems)):
            found = {
                other for stored, others in index.items() if is_misspelling(query, stored)
                for other in others
                if not known or not any(map(is_known, stems(other)))
            }
            if found:
                return found
        return set()

    def related(self, word: str) -> dict[str, float]:
        found = self._forms(word)
        if len(word) >= 4 and not any(letter.isdigit() for letter in word):
            for correction in self._corrections(word):
                for other in self._forms(correction):
                    found.setdefault(other, TYPO)
        return found

    def titles_starting(self, word: str) -> set[int]:
        related = self.related(word)
        return {position for position, first in enumerate(self.first_words) if first in related}

    def search(self, phrase: str) -> dict[int, tuple[float, float]]:
        matches = None
        for word in dict.fromkeys(tokens(phrase)):
            related = self.related(word)
            most_used = max((len(self.titles.get(other, ())) for other in related), default=0) or 1
            scores = {}
            for other, score in related.items():
                share = len(self.titles.get(other, ())) / most_used
                for index, value in ((self.titles, score), (self.extras, min(score, RELATED))):
                    for position in index.get(other, ()):
                        scores[position] = max((value, share), scores.get(position, (0.0, 0.0)))
            matches = scores if matches is None else {
                position: min(score, scores[position]) for position, score in matches.items() if position in scores
            }
        return matches or {}

    def ranked(self, phrase: str) -> list[tuple[int, float]]:
        starts = self.titles_starting((tokens(phrase) or [""])[0])
        found = self.search(phrase)
        order = sorted(found, key=lambda position: (
            found[position][0], (position in starts) + 2 * found[position][1],
        ), reverse=True)
        return [(position, found[position][0]) for position in order]


def _load(index: str) -> tuple[float, list, Lexicon]:
    points = qdrant.scroll_payloads(index, ["title", "text_categories"])
    lexicon = Lexicon(
        [payload.get("title") or "" for _, payload in points],
        [" ".join(payload.get("text_categories") or []) for _, payload in points],
    )
    _cache[index] = monotonic(), [point_id for point_id, _ in points], lexicon
    return _cache[index]


def _refresh(index: str) -> None:
    try:
        _load(index)
    except RuntimeError:
        pass
    finally:
        _locks[index].release()


def matches(index: str, phrase: str, limit: int) -> list[tuple[float, dict]]:
    entry = _cache.get(index)
    if entry is None:
        with _locks[index]:
            entry = _cache.get(index) or _load(index)
    elif monotonic() - entry[0] > REFRESH_SECONDS and _locks[index].acquire(blocking=False):
        Thread(target=_refresh, args=(index,), daemon=True).start()
    _, point_ids, lexicon = entry
    ranked = lexicon.ranked(phrase)[:limit]
    payloads = qdrant.payloads(index, [point_ids[position] for position, _ in ranked])
    return [
        (score, payloads[point_ids[position]])
        for position, score in ranked if point_ids[position] in payloads
    ]
