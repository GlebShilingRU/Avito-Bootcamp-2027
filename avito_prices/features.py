import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from .candidates import DIGITS, NUMBER, UNIT, find_candidates, MASK
from .data import Dialog, NONE

TOKENS = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)
UNIT_AT_END = re.compile(r"тыс|тыч|тыщ|тис|тыр|^[kкт]р?$|^kk$|^кк$|мил|мл|л[яи]м|^[мл]$")
CURRENCY = re.compile(r"[₽$€]|\bруб\w*|\d\s*(?:р|тр|тг|руб|рублей)(?![а-я])")
QUANTITY = re.compile(r"^\s*(?:шт|г[бб]|gb|км|мм|см|кг|л\b|процент|%|год|года|лет|час|дней|месяц|размер|м[²2])")
CUES = {
    "offer": r"забер|возьм|заби|купл|куплю|предлага|предлож|готов|приед|приех|подъед|могу|забрат|забир|дам\b|даю\b|давай|беру|устро|возьм|заинтерес|рассмотр|соглас|отдад|отдадите|смож",
    "budget": r"макс|бюджет|располага|потян|рассчитыва|предел|не больше|не более|на руках|только есть|всего есть|(?:^|\s)до\s",
    "bargain": r"торг|уступ|скид|сниз|подвин|последн|сниж|дешев|дорог|цен[ауеуы]|денег",
    "condition": r"если|прямо сейчас|налич|сегодня|завтра|самовывоз|без осмотр|на месте",
    "negation": r"не готов|не смогу|не могу|не устро|не интерес|дорого|не покуп|не рассматрива|нет смысл",
    "delivery": r"достав|пересыл|почт|сдэк|транспортн|отправ|курьер",
    "exchange": r"обмен|доплат|на мо[йюёе]|бартер",
    "quantity": r"пробег|вес|размер|объем|диагонал|мощност|номер|площад|километр|выпуск|артикул|модель",
    "question": r"сколько|какая цен|во сколько|поч[её]м|какой бюджет|подскаж",
}
CUES = {name: re.compile(pattern) for name, pattern in CUES.items()}
OFFER_PREFIX = re.compile(r"(?:^|\b)(?:за|до|по|максимум|бюджет|предлагаю|могу|готов|дам)\s*$")
STEM = re.compile(r"[а-яёa-z]{4,}")


def context_tokens(text):
    tokens = TOKENS.findall(text)
    return ["<num>" if token.isdecimal() else token for token in tokens]


def edge_tokens(features, name, tokens):
    for offset in range(1, 3):
        token = tokens[offset - 1] if len(tokens) >= offset else "<empty>"
        features[f"{name}_word_{offset}"] = token
        if offset == 1:
            features[f"{name}_stem"] = token[:4] if STEM.fullmatch(token) else token


def numeric_value(text):
    match = NUMBER.search(text)
    if not match:
        return 0.0
    number = re.sub(r"\s+", "", match[0])
    parts = re.split(r"[.,:'’/]", number)
    if len(parts) > 1 and not all(len(part) == 3 for part in parts[1:]):
        value = float(f"{parts[0][:12]}.{parts[1][:6]}")
    else:
        value = float("".join(parts)[:12])
    unit = UNIT.match(text, match.end())
    suffix = re.sub(r"[.\s]", "", unit[0]) if unit else ""
    if suffix in {"м", "m", "л", "мл", "kk", "кк"} or re.match(r"мил|мл|л[яи]м", suffix):
        value *= 1_000_000
    elif suffix:
        value *= 1_000
    return value


def neighbor_indices(sides):
    prev, nxt = [], [-1] * len(sides)
    seller = -1
    for index, side in enumerate(sides):
        prev.append(seller)
        if side:
            seller = index
    seller = -1
    for index in range(len(sides) - 1, -1, -1):
        nxt[index] = seller
        if sides[index]:
            seller = index
    return prev, nxt


def candidate_features(dialog: Dialog):
    messages = dialog.messages
    candidates = find_candidates(messages)
    if not candidates:
        return []
    sides = [message["side"] for message in messages]
    texts = [message["text"].lower().replace("ё", "е") for message in messages]
    masked = [MASK.sub(" ", text) for text in texts]
    flags = [{name: int(bool(pattern.search(text))) for name, pattern in CUES.items()} for text in masked]
    previous, following = neighbor_indices(sides)
    numeric_counts = Counter(
        number[0] for index, text in enumerate(masked) if sides[index] for number in DIGITS.finditer(text)
    )
    occurrences = Counter(candidate.text for candidate in candidates)
    per_message = Counter(candidate.message_idx for candidate in candidates)
    amounts = [numeric_value(candidate.text.lower()) for candidate in candidates]
    max_amount = max(amounts)
    positions = sorted(per_message)
    starts = Counter((candidate.message_idx, candidate.start) for candidate in candidates)
    rows = []

    for candidate, amount in zip(candidates, amounts):
        index, start, end, exact = candidate
        text = texts[index]
        fragment = exact.lower().replace("ё", "е")
        left, right = text[max(0, start - 80):start], text[end:end + 80]
        digits = DIGITS.findall(fragment)
        suffix = text[end:end + 1]
        first_digit = digits[0] if digits else ""
        prev, nxt = previous[index], following[index]
        features = {
            "vertical": dialog.vertical,
            "dialog_messages": len(messages),
            "buyer_messages": sides.count(False),
            "message_idx": index,
            "messages_after": len(messages) - index - 1,
            "seller_gap_before": index - prev if prev >= 0 else -1,
            "seller_gap_after": nxt - index if nxt >= 0 else -1,
            "first_candidate_message": int(index == positions[0]),
            "last_candidate_message": int(index == positions[-1]),
            "message_length": len(text),
            "chars_before": start,
            "chars_after": len(text) - end,
            "fragment_length": len(fragment),
            "digit_count": sum(map(len, digits)),
            "digit_groups": len(digits),
            "last_digits_zero": len(first_digit) - len(first_digit.rstrip("0")),
            "has_space": int(any(ch.isspace() for ch in fragment)),
            "has_letters": int(any(ch.isalpha() for ch in fragment)),
            "has_currency": int(bool(CURRENCY.search(fragment))),
            "has_scale": int(bool(UNIT_AT_END.search(re.sub(r"[\d.\s]", "", fragment)))),
            "has_decimal_or_group": int(bool(re.search(r"\d[.,]\d", fragment))),
            "has_range": int(bool(re.search(r"\d\s*[-–—]\s*\d", fragment))),
            "has_rate": int("/" in fragment or " в " in fragment),
            "ends_with_dot": int(fragment.endswith(".")),
            "year_like": int(len(first_digit) == 4 and 1900 <= int(first_digit) <= 2035),
            "amount_log": math.log1p(amount),
            "relative_amount": amount / max_amount if max_amount else 0.0,
            "largest_amount": int(amount > 0 and amount == max_amount),
            "dialog_candidates": len(candidates),
            "message_candidates": per_message[index],
            "same_start_candidates": starts[index, start],
            "exact_occurrences": occurrences[exact],
            "seller_same_digits": numeric_counts[first_digit],
            "offer_prefix": int(bool(OFFER_PREFIX.search(left))),
            "quantity_after": int(bool(QUANTITY.match(right))),
            "question_mark": int("?" in text),
            "adjacent_alpha_left": int(start > 0 and text[start - 1].isalpha()),
            "adjacent_alpha_right": int(suffix.isalpha()),
            "adjacent_digit_right": int(suffix.isdecimal()),
            "right_starts_unit": int(bool(UNIT.match(text, end))),
            "left_ends_digit": int(bool(re.search(r"\d[ .,'’/-]*$", left))),
            "right_starts_digit": int(bool(re.match(r"[ .,'’/-]*\d", right))),
            "fragment_shape": DIGITS.sub("0", fragment),
        }
        for name, pattern in CUES.items():
            features[f"message_{name}"] = flags[index][name]
            features[f"left_{name}"] = int(bool(pattern.search(left[-45:])))
            features[f"right_{name}"] = int(bool(pattern.search(right[:45])))
        for name in ("bargain", "offer", "budget", "negation", "delivery"):
            features[f"seller_before_{name}"] = flags[prev][name] if prev >= 0 else 0
            features[f"seller_after_{name}"] = flags[nxt][name] if nxt >= 0 else 0
        edge_tokens(features, "left", context_tokens(left)[::-1])
        edge_tokens(features, "right", context_tokens(right))
        rows.append((exact, features))
    return rows


def make_table(dialogs):
    features, dialog_rows, fragments, correct = [], [], [], []
    for index, dialog in enumerate(dialogs):
        for fragment, row in candidate_features(dialog):
            features.append(row)
            dialog_rows.append(index)
            fragments.append(fragment)
            correct.append(dialog.target not in (NONE, None) and dialog.target == fragment)
    frame = pd.DataFrame.from_records(features)
    return (
        frame,
        np.asarray(dialog_rows, dtype=np.int32),
        np.asarray(fragments, dtype=object),
        np.asarray(correct, dtype=np.int8),
    )
