import numpy as np

from tcm_sd_lab.data.dataset import normalize
from tcm_sd_lab.evaluation.metrics import classification, probability_matrix, row_nll, score_matrix, targets

DIAGNOSTIC_CUE_PHRASES = (
    "诊断为",
    "确诊为",
    "中医诊断",
    "西医诊断",
    "入院诊断",
    "出院诊断",
    "证属",
    "辨证为",
)


def frequency_strata(training_y, n_classes):
    counts = np.bincount(training_y, minlength=n_classes)
    low, high = np.quantile(counts, [1 / 3, 2 / 3])
    tiers = ["tail" if count <= low else "head" if count >= high else "middle" for count in counts]
    return counts, tiers


def fixed_frequency_strata(train_counts, bins=(20, 100, 500)):
    counts = np.asarray(train_counts, dtype=np.int64)
    if counts.ndim != 1 or not len(counts) or np.any(counts < 0):
        raise ValueError("Expected one non-negative training count per class")
    labels = []
    for c in counts:
        lower = 1
        matched = None
        for upper in bins:
            if c <= upper:
                matched = f"{lower}-{upper}"
                break
            lower = upper + 1
        labels.append(matched if matched is not None else f"{lower}+")
    return tuple(labels)


def completeness(rows):
    return np.array([sum(bool(normalize(value)) for value in row["fields"].values()) for row in rows])


def diagnostic_phrase_mask(texts, phrases=DIAGNOSTIC_CUE_PHRASES):
    if not phrases or any(not isinstance(p, str) or not p for p in phrases):
        raise ValueError("Expected nonempty diagnostic cue phrases")
    return np.array([any(phrase in text for phrase in phrases) for text in texts], dtype=bool)


def _subset_metrics(scores, probs, member, y):
    n = int(len(y))
    if n == 0:
        return {"n": 0, "accuracy": None, "macro_f1": None, "calibrated_nll": None,
                "empirical_coverage": None, "mean_set_size": None}
    cls = classification(scores, y)
    hits = member[np.arange(n), y]
    return {
        "n": n,
        "accuracy": cls["accuracy"],
        "macro_f1": cls["macro_f1"],
        "top3_accuracy": cls["top3_accuracy"],
        "calibrated_nll": float(row_nll(probs, y).mean()),
        "empirical_coverage": float(hits.mean()),
        "mean_set_size": float(member.sum(axis=1).mean()),
    }


def diagnostic_sensitivity_summary(texts, scores, probs, prediction_sets, y, phrases=DIAGNOSTIC_CUE_PHRASES):
    """Aggregate sensitivity analysis for post-diagnostic wording without emitting raw patient text."""
    scores = score_matrix(scores)
    probs = probability_matrix(probs)
    member = np.asarray(prediction_sets)
    if probs.shape != scores.shape or member.shape != scores.shape or member.dtype.kind != "b":
        raise ValueError("Mismatched score, probability, or boolean prediction-set shapes")
    y = targets(y, scores.shape)
    if len(texts) != len(y):
        raise ValueError("Expected one text string per evaluated record")

    flagged = diagnostic_phrase_mask(texts, phrases=phrases)
    clean = ~flagged
    phrase_counts = {phrase: int(sum(phrase in text for text in texts)) for phrase in phrases}
    return {
        "phrases": list(phrases),
        "phrase_hit_counts": phrase_counts,
        "flagged_fraction": float(flagged.mean()),
        "all_records": _subset_metrics(scores, probs, member, y),
        "flagged_records": _subset_metrics(scores[flagged], probs[flagged], member[flagged], y[flagged]) if flagged.any() else _subset_metrics(scores[:0], probs[:0], member[:0], y[:0]),
        "clean_subset": _subset_metrics(scores[clean], probs[clean], member[clean], y[clean]) if clean.any() else _subset_metrics(scores[:0], probs[:0], member[:0], y[:0]),
    }
