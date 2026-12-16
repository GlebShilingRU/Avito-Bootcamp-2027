import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from .data import GROUPS, NONE

SEED = 42
FOLDS = 3
THRESHOLD_GRID = np.arange(0.05, 0.951, 0.01)


def fit_candidate_model(features, labels, categorical, threads):
    model = CatBoostClassifier(
        iterations=750,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=5,
        cat_features=categorical,
        thread_count=threads,
        task_type="CPU",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(features, labels)


def assign_folds(dialogs):
    """Группировка по chat_id и баланс по категории и наличию цены."""
    strata = defaultdict(list)
    rows_by_chat = defaultdict(list)
    for index, dialog in enumerate(dialogs):
        if not rows_by_chat[dialog.chat_id]:
            strata[(dialog.vertical, dialog.target != NONE)].append(dialog.chat_id)
        rows_by_chat[dialog.chat_id].append(index)

    if len(rows_by_chat) < FOLDS:
        raise ValueError(f"Для кросс-валидации нужно не менее {FOLDS} разных chat_id")

    rng = np.random.default_rng(SEED)
    assignment = np.empty(len(dialogs), dtype=np.int8)
    offset = 0
    for group in strata.values():
        rng.shuffle(group)
        for index, chat_id in enumerate(group):
            assignment[rows_by_chat[chat_id]] = (offset + index) % FOLDS
        offset = (offset + len(group)) % FOLDS
    return assignment


def out_of_fold_scores(dialogs, features, rows, labels, categorical, threads):
    assignment = assign_folds(dialogs)
    scores = np.full(len(features), np.nan)
    for fold in range(FOLDS):
        held_out = assignment == fold
        predict_rows = held_out[rows]
        model = fit_candidate_model(
            features.loc[~predict_rows], labels[~predict_rows], categorical, threads
        )
        scores[predict_rows] = model.predict_proba(features.loc[predict_rows])[:, 1]
        print(f"Фолд {fold + 1}/{FOLDS}. Диалогов вне обучения: {held_out.sum():,}")
    if not np.isfinite(scores).all():
        raise RuntimeError("Не получены оценки для всех кандидатов train")
    return scores


def best_candidates(size, rows, fragments, scores):
    choices = np.full(size, NONE, dtype=object)
    confidence = np.full(size, -np.inf)
    if len(rows):
        order = np.lexsort((-scores, rows))
        _, first = np.unique(rows[order], return_index=True)
        winners = order[first]
        choices[rows[winners]] = fragments[winners]
        confidence[rows[winners]] = scores[winners]
    return choices, confidence


def exact_f1(predicted, expected, matched):
    return 2 * matched / (predicted + expected) if predicted + expected else 0.0


def thresholds_from_oof(dialogs, choices, confidence):
    verticals = np.asarray([dialog.vertical for dialog in dialogs])
    targets = np.asarray([dialog.target for dialog in dialogs])
    curves, positives = {}, {}
    for vertical in GROUPS:
        group = verticals == vertical
        keep = confidence[group, None] >= THRESHOLD_GRID
        target = targets[group]
        exact = (choices[group] == target) & (target != NONE)
        positives[vertical] = int(np.count_nonzero(target != NONE))
        selected_count = keep.sum(axis=0)
        correct_count = (keep & exact[:, None]).sum(axis=0)
        curves[vertical] = np.asarray([
            exact_f1(p, positives[vertical], c)
            for p, c in zip(selected_count, correct_count)
        ])
    macro_curve = np.mean(list(curves.values()), axis=0)
    global_threshold = float(THRESHOLD_GRID[np.argmax(macro_curve)])

    # Для категорий с меньшим числом цен сильнее опираемся на общий порог.
    thresholds = {}
    for vertical in GROUPS:
        local = float(THRESHOLD_GRID[np.argmax(curves[vertical])])
        weight = positives[vertical] / (positives[vertical] + 150)
        thresholds[vertical] = round(weight * local + (1 - weight) * global_threshold, 3)
    return global_threshold, thresholds


def pick_predictions(dialogs, choices, confidence, thresholds):
    minimum = np.asarray([thresholds[dialog.vertical] for dialog in dialogs])
    return np.where(confidence >= minimum, choices, NONE)


def evaluate(dialogs, predictions):
    if len(dialogs) != len(predictions):
        raise ValueError("Число ответов не совпадает с числом диалогов")
    targets = np.asarray([dialog.target for dialog in dialogs], dtype=object)
    if any(target is None for target in targets):
        raise ValueError("Для оценки нужны эталонные цены")
    verticals = np.asarray([dialog.vertical for dialog in dialogs])
    predictions = np.asarray(predictions, dtype=object)
    has_prediction = predictions != NONE
    has_target = targets != NONE
    exact = (predictions == targets) & has_target

    print(f'{"Категория":<11} {"Цен найдено":>12} {"Цен всего":>11} {"Совпало":>9} {"F1":>9}')
    scores = []
    for vertical in GROUPS:
        mask = verticals == vertical
        predicted = int(np.count_nonzero(mask & has_prediction))
        expected = int(np.count_nonzero(mask & has_target))
        matched = int(np.count_nonzero(mask & exact))
        f1 = exact_f1(predicted, expected, matched)
        scores.append(f1)
        print(f"{vertical:<11} {predicted:>12} {expected:>11} {matched:>9} {f1:>9.6f}")

    macro_f1 = float(np.mean(scores))
    print(f"Macro-F1 = {macro_f1:.10f}")
    print(f"Micro-F1 = {exact_f1(has_prediction.sum(), has_target.sum(), exact.sum()):.10f}")
    print(f"Accuracy (с учётом NONE) = {np.mean(predictions == targets):.10f}")
    return macro_f1


def write_predictions(path: Path, dialogs, predictions):
    if len(predictions) != len(dialogs):
        raise ValueError("Число предсказаний не совпадает с числом диалогов")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("chat_id", "target_price"))
            writer.writerows((dialog.chat_id, price) for dialog, price in zip(dialogs, predictions))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
