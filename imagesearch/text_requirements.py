"""Interpreting explicit technical requirements and checking catalogue evidence."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from imagesearch.text_query import dress_color, words

_NUMBER = r"\d+(?:[.٫]\d+)?"
_INCH = r'(?:"|″|′′|inch(?:es)?\b|بوصة\b|بوصات\b|انش\b|انشات\b|انچ\b)'
_UNITS = {
    "inch": _INCH,
    "kg": r"(?:kg\b|kilograms?\b|kilos?\b|كيلو(?:غرام)?\b|كغم\b|كجم\b|ك\b)",
    "rpm": r"(?:rpm\b|دور[ةه]\s*(?:/\s*|في\s+)?دقيق[ةه]\b)",
    "litre": r"(?:lit(?:er|re)s?\b|لتر\b)",
    "hdmi_ports": r"(?:(?:[x×]\s*)?hdmi(?:\s+(?:ports?|inputs?))?\b|(?:منافذ|مداخل|منفذ|مدخل)\s+hdmi\b)",
}
_MEASURES = {
    name: re.compile(rf"(?<![\w.])({_NUMBER})\s*(?:-\s*)?{unit}")
    for name, unit in _UNITS.items()
}
_CONNECTORS = r"or|او|and|و|to|ال[ىي]|[-–—]"
_PAIRS = {
    name: re.compile(
        rf"(?<![\w.])({_NUMBER})(?:\s*{unit})?\s*({_CONNECTORS})\s*({_NUMBER})\s*(?:-\s*)?{unit}",
    ) for name, unit in _UNITS.items()
}
_RANGE = re.compile(rf'(?<!\w)({_NUMBER})\s*["″]?\s*(?:[-–—]|ال[ىي]|to)\s*["″]?\s*({_NUMBER})\s*{_INCH}')
_QUOTED_RANGE = re.compile(rf'"\s*({_NUMBER})\s*[-–—]\s*"\s*({_NUMBER})')
_LIST_SEPARATOR = r"(?:\s*(?:,|،)\s*(?:(?:or|and)\s+|[او]و\s*)?|\s*(?:\bor\b|\band\b|او|و)\s*)"
_ALTERNATIVE = re.compile(r"\b(?:or|او)\s*(?:(?:a|an|the|either)\s*)?$")
_EXCLUSION = re.compile(r"\b(?:excluding|except(?: for)?|not|مو|مش|باستثناء|عدا|ما عدا)\s+")
_HDMI_AFTER = re.compile(rf"\bhdmi(?:\s+(?:ports?|inputs?))?\s*[:x×]\s*({_NUMBER})(?![\w.])")
_HDMI_BEFORE = re.compile(rf"\b({_NUMBER})\s*(?:[x×]\s*)?hdmi(?:\s+ports?)?\b")
_HDMI_ARABIC = re.compile(rf"\b(?:مداخل|منافذ|مدخل|منفذ)\s+hdmi\s*[:x×]?\s*({_NUMBER})(?![\w.])")
_FEATURES = {
    "receiver": (r"\b(?:رسيفر داخلي|ريسيفر داخلي|مستقبل مدمج|built in receiver|integrated receiver)\b"),
    "dryer": (r"\b(?:نشافة|مجفف|تجفيف حراري|dryer|tumble drying)\b"),
    "webos": r"\bweb\s*os\b",
    "4k": r"\b(?:4k|ultra hd|uhd)\b",
    "tilt": r"\b(?:tilt(?:ing)?|ميلان|ميل|امالة|تميل|بتميل)\b",
    "swivel": r"\b(?:swivel(?:ing)?|rotat(?:e|ing|ion)|تلف|بتلف|دوران|يدور|حركة افقية)\b",
    "inverter": r"\b(?:inverter|inventer|انفرتر|انفيرتر|bldc)\b",
    "black": r"\b(?:black|اسود|سوداء)\b",
    "smart": r"\b(?:smart|سمارت|نظام ذكي|android tv|google tv|web\s*os)\b",
    "samsung": r"\b(?:samsung|سامسون[جغك])\b",
    "white": r"\b(?:white|ابيض|بيضاء)\b",
    "red": r"\b(?:red|احمر|حمراء)\b",
    "blue": r"\b(?:blue|ازرق|زرقاء)\b",
    "winter": r"\b(?:winter|شتوي[ةه]?|شتاء)\b",
    "evening": r"\b(?:evening|سهرة)\b",
    "wool": r"\b(?:wool(?:len)?|صوف)\b",
    "girls": r"\b(?:girls?|بناتي|بنات)\b",
    "tv_device": r"\b(?:تلفزيون|تليفزيون|tv|television)\b",
    "ac_device": r"\b(?:مكيف|air conditioner|ac unit)\b",
    "android": r"\b(?:android|اندرويد)\b",
    "hdmi": r"\bhdmi\b",
    "oled": r"\boled\b",
    "qled": r"\bqled\b",
    "steam": r"\b(?:steam|بخار|بالبخار)\b",
    "screen": r"\b(?:screen|display|شاشة|شاشه)\b",
    "belt": r"\b(?:belt|حزام)\b",
    "drive_belt": r"\b(?:drive belt|belt drive|قشاط|سير ناقل)\b",
    "floral": r"\b(?:floral|مزهر|مورد|مشجر)\b",
    "fixed": r"\b(?:fixed|ثابت[ةه]?)\b",
}
_TYPES = {
    "mount": r"\b(?:wall mount|wall bracket|tilting mount|(?:tv|monitor|screen|display) (?:wall )?(?:mount|bracket)|(?:حامل|حمالة) (?:شاشة|تلفزيون))\b",
    "stand": r"\b(?:tv stand|television stand|طاولة (?:شاشة|تلفزيون))\b",
    "tv_remote": r"^(?:ريموت|جهاز تحكم|(?:tv )?remote(?: control)?)\b",
    "receiver_device": r"^(?:رسيفر|ريسيفر|(?:digital )?receiver|set top box)\b",
    "washer": r"\b(?:غسالة|washing machine|washer)\b",
    "coffee_maker": r"\b(?:coffee maker|coffee machine|espresso machine|ماكي?ن[ةه] (?:(?:صناع[ةه]|صنع|تحضير) )?(?:ال)?قهو[ةه])\b",
    "dress": r"\b(?:فستان|فساتين|dress(?:es)?)\b",
    "outfit": r"\b(?:طقم|اطقم|outfit(?:s)?)\b",
    "jeans": r"\b(?:(?:بنطلون|بنطال|بناطيل) (?:من )?جينز|(?:denim )?jeans(?!\s+(?:skirt|jacket|shirt)))\b",
    "tv": r"\b(?:تلفزيون|تليفزيون|تلفزون|تي في|tv|television)\b",
    "display": r"\b(?:شاشة|screen|display|monitor)\b",
}
_ANCHORS = {
    "mount": (("حمالة شاشة", "ar"), ("TV Wall Mount", "en")),
    "stand": (("طاولة تلفزيون", "ar"), ("TV Stand", "en")),
    "tv_remote": (("ريموت", "ar"), ("Remote Control", "en")),
    "receiver_device": (("رسيفر", "ar"), ("Receiver", "en")),
    "washer": (("غسالة", "ar"), ("Washing Machine", "en")),
    "coffee_maker": (("ماكنة صناعة القهوة", "ar"), ("ماكنة صنع قهوة", "ar"), ("Coffee Maker", "en")),
    "tv": (("تلفزيون", "ar"), ("TV", "en"), ("شاشة", "ar")),
    "display": (("شاشة", "ar"), ("Display", "en")),
    "dress": (("فستان", "ar"), ("Dress", "en")),
    "outfit": (("طقم", "ar"), ("Outfit", "en")),
    "jeans": (("بنطلون جينز", "ar"), ("بنطال جينز", "ar"), ("jeans", "en")),
}
_APPAREL = ("dress", "outfit")
_APPAREL_FEATURES = ("black", "white", "red", "blue", "winter", "evening", "wool", "girls", "belt", "floral")
_TV_FEATURES = ("receiver", "webos", "4k", "black", "smart", "samsung", "android", "hdmi", "oled", "qled")
_FEATURES_BY_TYPE = {
    "mount": ("tilt", "swivel", "black", "fixed"),
    "stand": ("black",),
    "tv_remote": ("tv_device", "ac_device", "samsung"),
    "receiver_device": ("hdmi", "4k"),
    "washer": ("dryer", "inverter", "black", "steam", "drive_belt"),
    "coffee_maker": ("screen", "black"),
    "tv": _TV_FEATURES,
    "display": _TV_FEATURES,
    "dress": _APPAREL_FEATURES,
    "outfit": _APPAREL_FEATURES,
    "jeans": ("black", "white", "red", "blue", "belt"),
}
_NEGATION = re.compile(r"\b(?:بدون|دون|بلا|without|no|not|does not (?:have|include)|مش|وليس|ليس)\s+(?:a\s+|an\s+|any\s+|اي\s+)?$")
_OPERATOR_PATTERNS = (
    ("at_most", r"مش اكبر من|لا يزيد عن|حد اقصى|at most|up to|no more than|max(?:imum)?"),
    ("at_least", r"لا يقل عن|على الاقل|حد ادنى|at least|no less than|min(?:imum)?"),
    ("less_than", r"اقل من|under|below|less than"),
    ("greater_than", r"اكثر من|اكبر من|فوق|over|above|more than|greater than"),
)
_BETWEEN = re.compile(r"\b(?:between|بين|from|من)\s*$")
_EXPLICIT_CLAUSE = re.compile(r"\b(?:with|without(?: any)?|excluding|no|not|بدون|دون|بلا|مع|وليس)\s+")
_LOAD = re.compile(
    rf"\b(?:load(?: capacity)?|max(?:imum)? (?:load|weight)|supports up to|حمولة|يتحمل حتى)\s*:?\s*({_NUMBER})\s*{_UNITS['kg']}"
)
_BLACK_APPLIANCE = re.compile(
    r"\b(?:black (?:finish|body|cabinet)|(?:finish|body|cabinet) (?:is |in )?black|(?:هيكل|جسم) (?:اسود|باللون الاسود))\b"
)
_COLORS = {"black": "أسود", "white": "أبيض", "red": "أحمر", "blue": "أزرق"}
_SPEC_FEATURES = ("hdmi", "4k", "oled", "qled", "android", "webos", "inverter", "steam")


def _normalized(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().translate(str.maketrans("أإآٱى“”", 'ااااي""'))
    return re.sub(r"\bو(?=(?:بدون|دون|بلا|ليس)\b)", "و ", value)


def _number(value: str) -> float:
    return float(value.replace("٫", "."))


def _hdmi_port_count(document: str) -> float | None:
    counts = {
        _number(match)
        for pattern in (_HDMI_AFTER, _HDMI_BEFORE, _HDMI_ARABIC)
        for match in pattern.findall(document)
    }
    count = next(iter(counts)) if len(counts) == 1 else None
    return count if count is not None and count.is_integer() else None


def _evidence_words(value: str) -> str:
    value = re.sub(r"(?<=[\u0600-\u06ff])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u0600-\u06ff])", " ", value)
    normalized = " ".join(words(value))
    return re.sub(
        r"\bو(?=(?:انفرتر|انفيرتر|بخار|ازرق|احمر|اسود|ابيض|نشافة|شاشة|بدون|دون|بلا|ليس|تميل|بتميل|تلف|بتلف)\b)",
        "و ", normalized,
    )


def _subject(tokens: str) -> str:
    return re.split(r"\b(?:with|without|including|مع|بدون)\b", tokens, maxsplit=1)[0].strip()


def _product_type(tokens: str) -> str | None:
    return next((kind for kind, pattern in _TYPES.items() if re.search(pattern, tokens)), None)


def _feature(value: str, feature: str) -> bool | None:
    found = [
        not bool(_NEGATION.search(value[:match.start()]))
        for match in re.finditer(_FEATURES[feature], value)
    ]
    return found[0] if found and all(item == found[0] for item in found) else None


@dataclass(frozen=True)
class Measurement:
    unit: str
    operator: str
    values: tuple[float, ...]

    def accepts(self, value: float) -> bool:
        bound = self.values[0]
        match self.operator:
            case "range":
                return bound <= value <= self.values[1]
            case "at_most":
                return value <= bound
            case "less_than":
                return value < bound
            case "at_least":
                return value >= bound
            case "greater_than":
                return value > bound
            case "not_in":
                return value not in self.values
            case _:
                return value in self.values

    def accepts_mount_range(self, low: float, high: float) -> bool:
        if self.operator == "range":
            return low <= self.values[0] and self.values[1] <= high
        if self.operator in ("at_most", "less_than"):
            return self.accepts(low)
        if self.operator in ("at_least", "greater_than"):
            return self.accepts(high)
        if self.operator == "not_in":
            return all(value < low or value > high for value in self.values)
        return any(low <= value <= high for value in self.values)


def _measurements(phrase: str, unit: str, units: tuple[str, ...]) -> tuple[Measurement, ...]:
    conditions: list[Measurement] = []
    protected: list[tuple[int, int]] = []
    suffix = rf"(?:\s*-?\s*{_UNITS[unit]})"
    operand = rf"{_NUMBER}(?:{suffix})?"

    def record(match: re.Match, *measurements: Measurement) -> None:
        protected.append(match.span())
        conditions.extend(measurements)

    def overlaps(match: re.Match) -> bool:
        return any(match.start() < end and start < match.end() for start, end in protected)

    # An omitted unit can be inherited only when the query names just one kind of measurement.
    explicit_units = [name for name in units if _MEASURES[name].search(phrase)]
    for marker in _EXCLUSION.finditer(phrase):
        excluded = re.compile(rf"(?<!\w){operand}(?:{_LIST_SEPARATOR}{operand})*").match(phrase, marker.end())
        if not excluded:
            continue
        stated = [name for name in units if _MEASURES[name].search(excluded[0])]
        if stated != [unit] and (stated or explicit_units != [unit]):
            continue
        # Do not inherit inches for a number immediately followed by a different explicit unit.
        if not stated and any(_MEASURES[name].match(phrase, excluded.start()) for name in _UNITS if name != unit):
            continue
        values = tuple(_number(value) for value in re.findall(_NUMBER, excluded[0]))
        record(excluded, Measurement(unit, "not_in", values))
        before = re.search(rf"(?<![\w.])({_NUMBER})\s*$", phrase[:marker.start()])
        if before and not overlaps(before):
            record(before, Measurement(unit, "equal", (_number(before[1]),)))

    options = re.compile(rf"(?<![\w.]){operand}(?:{_LIST_SEPARATOR}{operand})*{_LIST_SEPARATOR}{_NUMBER}{suffix}")
    for match in options.finditer(phrase):
        if overlaps(match) or not re.search(r"\bor\b|او", match[0]):
            continue
        values = tuple(dict.fromkeys(_number(value) for value in re.findall(_NUMBER, match[0])))
        record(match, Measurement(unit, "one_of", values))

    operators = "|".join(pattern for _, pattern in _OPERATOR_PATTERNS)
    shared_bounds = re.compile(
        rf"\b({operators})\s+({_NUMBER})\s+(?:and|but|و)\s*({operators})\s+({_NUMBER}){suffix}"
    )
    for match in shared_bounds.finditer(phrase):
        if overlaps(match):
            continue
        bounds = (
            Measurement(unit, operator, (_number(value),))
            for wording, value in ((match[1], match[2]), (match[3], match[4]))
            for operator, pattern in _OPERATOR_PATTERNS if re.fullmatch(pattern, wording)
        )
        record(match, *bounds)

    for pair in _PAIRS[unit].finditer(phrase):
        if overlaps(pair):
            continue
        left, connector, right = pair.groups()
        values = (_number(left), _number(right))
        if connector in ("or", "او"):
            record(pair, Measurement(unit, "one_of", values))
        elif connector not in ("and", "و") or _BETWEEN.search(phrase[:pair.start()]):
            record(pair, Measurement(unit, "range", tuple(sorted(values))))
        else:
            record(pair, *(Measurement(unit, "equal", (value,)) for value in values))
    for match in _MEASURES[unit].finditer(phrase):
        if overlaps(match):
            continue
        prefix = phrase[:match.start()]
        operator = next(
            (name for name, pattern in _OPERATOR_PATTERNS if re.search(rf"\b(?:{pattern})\s*$", prefix)),
            "equal",
        )
        conditions.append(Measurement(unit, operator, (_number(match[1]),)))
    return tuple(conditions)


def _feature_groups(tokens: str, product_type: str) -> tuple[tuple[tuple[str, bool], ...], ...]:
    features = []
    for name in _FEATURES_BY_TYPE[product_type]:
        pattern = r"\b(?:smart|سمارت|نظام ذكي)\b" if name == "smart" else _FEATURES[name]
        for match in re.finditer(pattern, tokens):
            features.append((match.start(), match.end(), (name, not bool(_NEGATION.search(tokens[:match.start()])))))
    groups = []
    previous_end = 0
    for start, end, feature in sorted(features):
        if groups and _ALTERNATIVE.fullmatch(tokens[previous_end:start].strip()):
            groups[-1].append(feature)
        else:
            groups.append([feature])
        previous_end = end
    return tuple(tuple(group) for group in groups)


def _unsupported_clauses(phrase: str, product_type: str, units: tuple[str, ...]) -> tuple[str, ...]:
    unsupported = []
    clauses = _EXPLICIT_CLAUSE.split(phrase)[1:]
    for clause in clauses:
        for fragment in re.split(r"\b(?:and|but also|but|or|ثم|او)\b", clause):
            fragment = fragment.strip(" ,،")
            if not words(fragment):
                continue
            fragment_words = " ".join(words(fragment))
            if any(re.search(_FEATURES[name], fragment_words) for name in _FEATURES_BY_TYPE[product_type]):
                continue
            if any(_MEASURES[unit].search(fragment) or _PAIRS[unit].search(fragment) for unit in units):
                continue
            if re.fullmatch(rf"(?:{_NUMBER}|[a-z]{{1,2}})", fragment):
                continue
            unsupported.append(fragment)
    explicit_specs = set(_SPEC_FEATURES).difference(_FEATURES_BY_TYPE[product_type])
    phrase_words = _evidence_words(phrase)
    for feature in sorted(explicit_specs):
        match = re.search(_FEATURES[feature], phrase_words)
        if match and not any(match[0] in fragment for fragment in unsupported):
            unsupported.append(match[0])
    age = re.search(r"\b\d+\s*[- ]\s*years?\s*[- ]\s*old\b", phrase)
    if age:
        unsupported.append(age[0])
    return tuple(dict.fromkeys(unsupported))


@dataclass(frozen=True)
class Requirements:
    product_type: str
    measurements: tuple[Measurement, ...]
    feature_groups: tuple[tuple[tuple[str, bool], ...], ...]
    unsupported: tuple[str, ...] = ()

    @property
    def type_only(self) -> bool:
        return not (self.measurements or self.feature_groups or self.unsupported)

    @property
    def anchors(self) -> tuple[tuple[str, str], ...]:
        return _ANCHORS[self.product_type]

    @property
    def apparel_terms(self) -> tuple[tuple[str, str], ...]:
        if self.product_type not in _APPAREL:
            return ()
        noun = self.anchors[0][0]
        labels = {"black": "أسود", "white": "أبيض", "red": "أحمر", "blue": "أزرق",
                  "winter": "شتوي", "evening": "سهرة", "wool": "صوف", "girls": "بناتي"}
        return tuple(
            (f"{noun} {labels[name]}", "ar")
            for group in self.feature_groups for name, expected in group if expected and name in labels
        )

    def matches(self, payload: dict) -> bool:
        if self.unsupported:
            return False
        titles = tuple(filter(None, (
            payload.get("title"), payload.get("text_catalogue_title"),
        )))
        categories = payload.get("text_categories") or []
        title = " ".join((*titles, *categories))
        head = _evidence_words(title)
        document = _normalized(payload.get("text_document") or title)
        detected = next(
            (kind for name in (*titles, *categories) if (kind := _product_type(_subject(_evidence_words(name))))),
            None,
        )
        types = {self.product_type}
        if self.product_type == "display":
            types.add("tv")
        if self.product_type == "tv" and detected == "display" and re.search(
            r"\b(?:android tv|smart tv|google tv|smart android)\b", _evidence_words(document),
        ):
            types.add("display")
        if detected not in types:
            return False
        if not all(self._matches_measurement(condition, _normalized(title), document) for condition in self.measurements):
            return False
        evidence = _evidence_words(f"{title} {document}")
        primary_dress_color = dress_color(payload.get("text_catalogue_title") or title) if self.product_type == "dress" else None

        def confirmed(name: str, expected: bool) -> bool:
            if self.product_type == "dress" and name in _COLORS and expected:
                if primary_dress_color:
                    value = primary_dress_color == _COLORS[name]
                else:
                    pattern = _FEATURES[name].removeprefix(r"\b").removesuffix(r"\b")
                    value = bool(re.search(rf"\b(?:colou?r(?: is)?|اللون|بلون) {pattern}\b", evidence))
            elif name == "black" and self.product_type == "washer":
                # A black door or control panel does not establish the washer's body color.
                value = _feature(head, name)
                if value is None and _BLACK_APPLIANCE.search(_evidence_words(document)):
                    value = True
            else:
                value = _feature(evidence, name)
            if name == "hdmi" and (count := _hdmi_port_count(document)) is not None:
                value = count > 0
            if value is None and name in ("android", "webos"):
                alternative = "webos" if name == "android" else "android"
                if _feature(evidence, alternative) is True and not re.search(_FEATURES[name], evidence):
                    value = False
            return value is expected
        return all(any(confirmed(name, expected) for name, expected in group) for group in self.feature_groups)

    def _matches_measurement(self, condition: Measurement, title: str, document: str) -> bool:
        if condition.unit == "inch" and self.product_type in ("mount", "stand"):
            ranges = _RANGE.findall(document) + _QUOTED_RANGE.findall(document)
            if ranges:
                return any(condition.accepts_mount_range(*sorted((_number(low), _number(high)))) for low, high in ranges)
        if condition.unit == "kg" and self.product_type in ("mount", "stand"):
            # The query describes the weight to support, not the mount's own weight.
            return any(condition.accepts_mount_range(0.0, _number(value)) for value in _LOAD.findall(document))
        if condition.unit == "hdmi_ports":
            count = _hdmi_port_count(document)
            return count is not None and condition.accepts(count)
        pattern = _MEASURES[condition.unit]
        values = [_number(value) for value in (pattern.findall(title) or pattern.findall(document))]
        if condition.unit == "rpm":
            values = [value for value in values if 100 <= value <= 2500]
        return any(condition.accepts(value) for value in values)


def parse(phrase: str) -> Requirements | None:
    normalized = _normalized(phrase)
    tokens = _evidence_words(phrase)
    subject = _subject(tokens)
    product_type = _product_type(subject)
    if product_type is None:
        return None
    units = {
        "washer": ("kg", "rpm"),
        "mount": ("inch", "kg"),
        "stand": ("inch", "kg"),
        "tv": ("inch", "hdmi_ports"),
        "display": ("inch", "hdmi_ports"),
        "coffee_maker": ("litre",),
    }.get(product_type, ())
    measurements = tuple(condition for unit in units for condition in _measurements(normalized, unit, units))
    groups = _feature_groups(tokens, product_type)
    unsupported = _unsupported_clauses(normalized, product_type, units)
    for marker in _EXCLUSION.finditer(normalized):
        excluded = re.match(_NUMBER, normalized[marker.end():])
        if excluded and not any(
            condition.operator == "not_in" and _number(excluded[0]) in condition.values
            for condition in measurements
        ):
            unsupported += (f"{marker[0]}{excluded[0]}",)
    bare_type = product_type in ("tv", "display", "mount", "dress", "jeans", "coffee_maker") and bool(
        re.fullmatch(_TYPES[product_type], tokens)
    )
    if product_type == "dress" and tokens in ("فستان", "فساتين"):
        # Keep the established Arabic title-first path for the generic catalogue query.
        bare_type = False
    if product_type in _APPAREL and not bare_type and not unsupported and sum(map(len, groups)) < 2 and not any(
        not expected for group in groups for _, expected in group
    ):
        return None
    if not measurements and not groups and not unsupported and not bare_type and product_type not in ("tv_remote", "stand"):
        return None
    return Requirements(product_type, measurements, groups, unsupported)
