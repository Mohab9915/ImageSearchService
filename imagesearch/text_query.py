"""Query normalization shared by catalogue retrieval and product ranking."""
from __future__ import annotations

import re
import unicodedata

_ARABIC_FORMS = str.maketrans("أإآٱى", "ااااي")
_INCHES = re.compile(r'(?<![\w.])(\d+(?:[.٫]\d+)?)\s*(?:"|″|inches\b|inch\b|بوصات?\b|بوصة\b|[إا]نش\b)', re.IGNORECASE)
_REQUEST_PREFIX = re.compile(
    r"^(?:بدي|بدّي|أريد|اريد|عايز|عايزة|ابي|أبي|i want|i need|show me)\s+",
    re.IGNORECASE,
)
_ALIASES = (
    (r"(?:a\s+)?dress(?:es)?", "فستان"),
    (r"(?:denim\s+)?jeans", "بنطلون جينز"),
    (r"(?:tv|television) (?:wall )?(?:mount|bracket)", "حمالة شاشة"),
    (r"(?:حامل|حمالة)\s+(?:تلفزيون|شاشة)\s+(?:جداري[ةه]?)", "حمالة شاشة"),
    (r"(?:سمارت\s+تي\s*في|تي\s*في\s+سمارت)", "تلفزيون سمارت"),
    (r"(?:شنط[ةه]|حقيب[ةه]|حقائب)\s+كتف|shoulder bags?", "حقائب كتف"),
    (r"leather belts?", "احزمة جلد"),
    (r"(?:a\s+)?winter dress(?:es)?", "فستان شتوي"),
)
_DRESS_COLORS = {
    "black": "أسود", "white": "أبيض", "red": "أحمر", "blue": "أزرق",
    "green": "أخضر", "pink": "زهري", "beige": "بيج",
}


def words(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value).casefold().translate(_ARABIC_FORMS)
    value = "".join(c for c in value if c != "ـ" and unicodedata.category(c) != "Mn")
    return re.findall(r"[^\W_]+", value)


def clean(phrase: str) -> str:
    value = unicodedata.normalize("NFC", phrase).replace("ـ", "")
    value = "".join(c for c in value if unicodedata.category(c) not in ("Mn", "Cf"))
    value = re.sub(r"[.,،؛;:!?؟…]+(?=\s|$)", "", value)
    value = re.sub(r"^[\"'«»“”‘’\s]+|(?<!\d)[\"'«»“”‘’\s]+$", "", value)
    return " ".join(value.split())


def with_taa(phrase: str) -> str:
    return re.sub(r"ه\b", "ة", phrase)


def intent(phrase: str) -> str:
    return _REQUEST_PREFIX.sub("", phrase).strip() or phrase


def catalogue_alias(phrase: str) -> str:
    normalized = " ".join(words(phrase))
    dress = re.fullmatch(r"(?:a\s+)?([a-z]+) dress(?:es)?|فستان ([a-z]+)", normalized)
    if dress and (color := _DRESS_COLORS.get(dress.group(1) or dress.group(2))):
        return f"فستان {color}"
    for pattern, replacement in _ALIASES:
        if re.fullmatch(pattern, normalized):
            return replacement
    return phrase


def screen_sizes(value: str) -> set[float]:
    return {float(match.replace("٫", ".")) for match in _INCHES.findall(value)}


def dress_color(value: str) -> str | None:
    tokens = words(value)
    colors = {words(color)[0]: color for color in _DRESS_COLORS.values()}
    qualifiers = {"شتوي", "صيفي", "سهرة", "تركي", "كاجوال", "طويل", "قصير"}
    for index, token in enumerate(tokens):
        if token == "فستان":
            for adjective in tokens[index + 1:]:
                if adjective not in qualifiers:
                    return colors.get(adjective)
        if token == "dress" and index and tokens[index - 1] in _DRESS_COLORS:
            return _DRESS_COLORS[tokens[index - 1]]
    return None
