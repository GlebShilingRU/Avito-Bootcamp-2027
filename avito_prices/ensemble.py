from dataclasses import dataclass

import numpy as np

from .baseline import (
    best_candidates, exact_f1, pick_predictions, thresholds_from_oof,
)
from .data import GROUPS, NONE

WEIGHTS = np.linspace(0.0, 1.0, 6)


@dataclass(frozen=True)
class Blend:
    weights: dict[str, float]
    thresholds: dict[str, float]


def mix_scores(dialogs, rows, base_scores, context_scores, weights):
    weights_by_dialog = np.asarray([weights[d.vertical] for d in dialogs])
    weights_by_candidate = weights_by_dialog[rows]
    return base_scores + weights_by_candidate * (context_scores - base_scores)


def decode(dialogs, rows, fragments, scores, thresholds):
    choices, confidence = best_candidates(len(dialogs), rows, fragments, scores)
    return pick_predictions(dialogs, choices, confidence, thresholds)


def f1_by_vertical(dialogs, predictions):
    categories = np.asarray([dialog.vertical for dialog in dialogs])
    gold = np.asarray([dialog.target for dialog in dialogs])
    pred = np.asarray(predictions)
    group_scores = {}
    for vertical in GROUPS:
        mask = categories == vertical
        expected, predicted = gold[mask], pred[mask]
        num_predicted = np.count_nonzero(predicted != NONE)
        num_expected = np.count_nonzero(expected != NONE)
        num_matched = np.count_nonzero((predicted == expected) & (expected != NONE))
        group_scores[vertical] = exact_f1(num_predicted, num_expected, num_matched)
    return group_scores


def fit_blend(dialogs, rows, fragments, base_oof, context_oof):
    # Оцениваем веса на train по кандидатам, получившим оценку вне своего фолда.
    trials = []
    for weight in WEIGHTS:
        scores = base_oof + weight * (context_oof - base_oof)
        choices, confidence = best_candidates(len(dialogs), rows, fragments, scores)
        _, thresholds = thresholds_from_oof(dialogs, choices, confidence)
        predictions = pick_predictions(dialogs, choices, confidence, thresholds)
        candidate_scores = f1_by_vertical(dialogs, predictions)
        trials.append(candidate_scores)

    global_index = max(range(len(trials)), key=lambda i: np.mean(list(trials[i].values())))
    global_weight = WEIGHTS[global_index]
    positives = {v: sum(d.vertical == v and d.target != NONE for d in dialogs) for v in GROUPS}
    weights = {}
    for vertical in GROUPS:
        local_index = max(
            range(len(trials)), key=lambda i: (trials[i][vertical], -abs(i - global_index))
        )
        # Вес категории с небольшим числом цен прижимаем к общему.
        support = positives[vertical]
        local_weight = WEIGHTS[local_index]
        weights[vertical] = round(float((support * local_weight + 350 * global_weight) / (support + 350)), 3)

    scores = mix_scores(dialogs, rows, base_oof, context_oof, weights)
    choices, confidence = best_candidates(len(dialogs), rows, fragments, scores)
    _, thresholds = thresholds_from_oof(dialogs, choices, confidence)
    return Blend(weights, thresholds)
