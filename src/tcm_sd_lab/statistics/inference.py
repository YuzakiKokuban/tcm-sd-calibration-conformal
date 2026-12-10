import numpy as np
from scipy.stats import binomtest

from tcm_sd_lab.evaluation.metrics import macro_f1_from_counts,probability_matrix,row_nll,score_matrix,targets


def bootstrap(statistic, groups, *, repetitions=2000, seed=2026, level=.95):
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) < 2 or repetitions < 1 or not 0 < level < 1:
        raise ValueError("Invalid bootstrap sample or settings")
    _, membership = np.unique(groups, return_inverse=True)
    count = int(membership.max()) + 1
    if count < 2:
        raise ValueError("At least two independent resampling units are needed")
    grouped = [[] for _ in range(count)]
    for index, code in enumerate(membership):
        grouped[code].append(index)
    group_indices = [np.asarray(indices) for indices in grouped]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        sampled = rng.integers(count, size=count)
        draws.append(statistic(np.concatenate([group_indices[code] for code in sampled])))
    tail = (1 - level) / 2
    interval = np.quantile(draws, [tail, 1 - tail], axis=0)
    return {"point": np.asarray(statistic(np.arange(len(groups)))).tolist(),
            "lower": interval[0].tolist(), "upper": interval[1].tolist(),
            "level": level, "repetitions": repetitions, "seed": seed, "n_groups": count}


def paired_model_comparison(y,candidate_scores,candidate_probabilities,reference_scores,reference_probabilities,groups,
                            *,repetitions=2000,seed=2026,level=.95):
    candidate_scores=score_matrix(candidate_scores);reference_scores=score_matrix(reference_scores)
    if candidate_scores.shape!=reference_scores.shape:raise ValueError('Model class coordinates differ')
    y=targets(y,candidate_scores.shape)
    candidate_probabilities=probability_matrix(candidate_probabilities)
    reference_probabilities=probability_matrix(reference_probabilities)
    if candidate_probabilities.shape!=candidate_scores.shape or reference_probabilities.shape!=reference_scores.shape:
        raise ValueError('Probability and score coordinates differ')
    candidate_prediction=candidate_scores.argmax(axis=1);reference_prediction=reference_scores.argmax(axis=1)
    candidate_loss=row_nll(candidate_probabilities,y);reference_loss=row_nll(reference_probabilities,y)
    n_classes=candidate_scores.shape[1]
    def macro(indices,prediction):
        selected_y=y[indices]
        return macro_f1_from_counts(np.bincount(selected_y*n_classes+prediction[indices],minlength=n_classes*n_classes).reshape(n_classes,n_classes))
    return {
        'accuracy':bootstrap(lambda idx:float(np.mean((candidate_prediction[idx]==y[idx]).astype(float)-(reference_prediction[idx]==y[idx]).astype(float))),groups,repetitions=repetitions,seed=seed,level=level),
        'macro_f1':bootstrap(lambda idx:macro(idx,candidate_prediction)-macro(idx,reference_prediction),groups,repetitions=repetitions,seed=seed,level=level),
        'nll':bootstrap(lambda idx:float(np.mean(candidate_loss[idx]-reference_loss[idx])),groups,repetitions=repetitions,seed=seed,level=level),
    }


def mcnemar(a_correct, b_correct):
    a = np.asarray(a_correct)
    b = np.asarray(b_correct)
    if (a.ndim != 1 or not len(a) or a.shape != b.shape
            or not np.isin(a, (0, 1)).all() or not np.isin(b, (0, 1)).all()):
        raise ValueError("Expected paired binary outcomes")
    a, b = a.astype(bool), b.astype(bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(b & ~a))
    discordant = a_only + b_only
    return {"a_only": a_only, "b_only": b_only,
            "p_value": float(binomtest(a_only, discordant).pvalue) if discordant else 1.0}


def holm(p_values):
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Expected a vector of p-values in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted
