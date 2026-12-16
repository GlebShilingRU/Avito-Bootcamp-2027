import re
from typing import NamedTuple

SPACE = r"[ \t\xa0\u202f\u2009]"
GAP = SPACE + "*"
BOUNDARY = r"(?![^\W\d_])"
FLAGS = re.IGNORECASE

MASK = re.compile(r"<[A-Z_0-9#-]+>|\\u[0-9a-fA-F]{4}")
DIGITS = re.compile(r"\d+")
NUMBER = re.compile(
    rf"\d+(?:(?:[.,:'’/]\d+)|(?:{SPACE}\d{{3}}(?!\d))){{0,6}}"
)
SPACED_DIGITS = re.compile(rf"\d(?:{SPACE}\d(?!\d)){{2,8}}")
RANGE = re.compile(rf"{GAP}[-–—]{GAP}(?:{NUMBER.pattern})")
SCALE = (
    r"(?:тыс(?:[яищч][чщ]?[аиуе]?)?|тыщ[ауи]?|тис(?:ич)?|тысяч[аиуе]?|тисич|"
    r"тисяч|тыч|тыр|тсч|млн|миллион(?:а|ов)?|мил?|млрд|мл|"
    r"лям(?:а|ов|он)?|лимон(?:а|ов)?|миль|кк|kk|[ктkмmл])"
)
CURRENCY = (
    r"(?:₽|\$|€|руб(?:лей|ля|ль|ле)?|р|рэ|лур|тенге|тг|"
    r"доллар(?:а|ов)?|usd|eur|rub|дирхам(?:а|ов)?)"
)
UNIT = re.compile(rf"{GAP}{SCALE}{BOUNDARY}", FLAGS)
MONEY = re.compile(rf"{GAP}\.?{GAP}{CURRENCY}{BOUNDARY}", FLAGS)
BOTH = re.compile(rf"{GAP}{SCALE}\.?{GAP}{CURRENCY}{BOUNDARY}", FLAGS)
COMPOSITE = re.compile(rf"{GAP}{SCALE}{GAP}\d{{2,3}}(?!\d)", FLAGS)
PERIOD = re.compile(
    rf"{GAP}(?:/{GAP}|в{SPACE}+|за{SPACE}+)"
    rf"(?:мес(?:яц)?|сутки|день|час|м[²2]|кв\.?{GAP}м|квадрат|кг){BOUNDARY}",
    FLAGS,
)
WORD = re.compile(
    r"(?<!\w)(?:ноль|один|одна|одно|одну|дв[ае]|об[ае]|три|четыре|пять|шесть|семь|"
    r"восемь|девять|десять|[а-яё]*надцать|[а-яё]+дцать|двести|триста|"
    r"четыреста|[а-яё]+сот|(?:пять|шесть|семь|восемь)десят|пятьсят|"
    r"двестиписят|сорок|сто|ста|девяносто|полтор[аы]|сот(?:к[аиу]|ен|ни)|"
    r"двушк[ауи]|двоечк[ау]|тр[её]шк[ауи]|пят[её]рк[ауи]|пятихатк[ауи]|"
    r"полтин(?:ник)?[ау]?|полтос[ау]?|десятк[ауи]|единичк[ауи]|пару|"
    r"косар[ьяей]|тыс(?:яч[аиуе]?|щ[ау]?)?|тыщ[ау]?|"
    r"(?:пол)?ми(?:лл?|ль)ион(?:а|ов)?|мильон(?:а|ов)?|"
    r"лям(?:чик|он|а|ов)?|лимон(?:а|ов)?)\b",
    FLAGS,
)
PREFIX = re.compile(rf"[₽$€]{GAP}$")
EXTRA = re.compile(rf"{GAP}(?:\+{GAP}(?:-|ку|сч[её]тчики|коммуналка)|[-–]ку)", FLAGS)


class Candidate(NamedTuple):
    message_idx: int
    start: int
    end: int
    text: str


def candidate_spans(raw):
    text = MASK.sub(lambda match: "\uffff" * len(match[0]), raw)
    spans = set()

    def add(start, end):
        spans.add((start, end))
        if text.startswith(".", end):
            spans.add((start, end + 1))

    def add_forms(start, end):
        ends = {end}
        for pattern in (UNIT, MONEY, BOTH):
            match = pattern.match(text, end)
            if match:
                ends.add(match.end())
        for stop in ends:
            add(start, stop)
            for pattern in (PERIOD, EXTRA):
                match = pattern.match(text, stop)
                if match:
                    add(start, match.end())

    for match in DIGITS.finditer(text):
        start, end = match.span()
        prefix = PREFIX.search(text, max(start - 12, 0), start)
        starts = (start,) if prefix is None else (start, prefix.start())
        ends = {end}
        for pattern in (NUMBER, SPACED_DIGITS):
            number = pattern.match(text, start)
            if number:
                ends.add(number.end())
        for stop in tuple(ends):
            for pattern in (RANGE, COMPOSITE):
                combined = pattern.match(text, stop)
                if combined:
                    ends.add(combined.end())

        for left in starts:
            for stop in ends:
                add_forms(left, stop)

    words = list(WORD.finditer(text))
    for index, word in enumerate(words):
        start, end = word.span()
        add_forms(start, end)
        for following in words[index + 1:index + 6]:
            if not text[end:following.start()].isspace():
                break
            end = following.end()
            add_forms(start, end)

    return sorted(spans)


def find_candidates(messages):
    candidates = []
    for index, message in enumerate(messages):
        if message["side"] is not False:
            continue
        raw = message["text"]
        candidates.extend(
            Candidate(index, start, end, raw[start:end])
            for start, end in candidate_spans(raw)
        )
    return candidates
