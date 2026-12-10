from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Protocol

import numpy as np

from tcm_sd_lab.evaluation.metrics import probability_matrix, targets


class NonconformityScore(Protocol):
    """Extension point for APS/RAPS. Preserve exchangeability under any randomization."""

    def __call__(self, probabilities: np.ndarray) -> np.ndarray: ...


def lac(probabilities):
    return 1.0 - probabilities


class RAPSScore:
    """Regularized Adaptive Prediction Sets (Angelopoulos et al., 2021).

    When ``penalty == 0``, reduces identically to Adaptive Prediction Sets (Romano et al., 2020).
    In deterministic mode (``randomized=False``), equivalent to setting ``u = 1`` for every case,
    guaranteeing identical clinical candidate sets for identical inputs with conservative coverage.
    In randomized mode (``randomized=True``), draws one independent ``U_i ~ Uniform(0, 1)`` per case
    from a stateful generator so calibration and evaluation draws remain independent and exchangeable.
    """

    def __init__(self, k_reg: int = 1, penalty: float = 0.0, randomized: bool = False, seed: int | None = None):
        if isinstance(k_reg, bool) or not isinstance(k_reg, (int, np.integer)) or int(k_reg) < 1:
            raise ValueError("k_reg must be a positive integer")
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float, np.floating)) or not np.isfinite(penalty) or float(penalty) < 0.0:
            raise ValueError("penalty must be a finite non-negative number")
        self.k_reg = int(k_reg)
        self.penalty = float(penalty)
        self.randomized = bool(randomized)
        self.seed = seed
        self._rng = np.random.default_rng(seed) if self.randomized else None

    def __call__(self, probabilities: np.ndarray) -> np.ndarray:
        probs = probability_matrix(probabilities)
        order = np.argsort(-probs, axis=1, kind="stable")
        sorted_probs = np.take_along_axis(probs, order, axis=1)

        prefix_mass = np.zeros_like(sorted_probs)
        prefix_mass[:, 1:] = np.cumsum(sorted_probs[:, :-1], axis=1)

        ranks = np.arange(1, probs.shape[1] + 1, dtype=float)
        preceding_penalty = self.penalty * np.maximum(0.0, ranks - 1.0 - self.k_reg)
        step_penalty = self.penalty * (ranks > self.k_reg).astype(float)

        if self.randomized:
            u = self._rng.uniform(0.0, 1.0, size=(len(probs), 1))
            sorted_scores = prefix_mass + preceding_penalty + u * (sorted_probs + step_penalty)
        else:
            sorted_scores = prefix_mass + sorted_probs + (preceding_penalty + step_penalty)

        scores = np.empty_like(sorted_scores)
        np.put_along_axis(scores, order, sorted_scores, axis=1)
        return scores

    def to_dict(self):
        return {
            "method": "aps" if self.penalty == 0.0 else "raps",
            "k_reg": self.k_reg,
            "penalty": self.penalty,
            "randomized": self.randomized,
            "seed": self.seed,
        }


class APSScore(RAPSScore):
    """Adaptive Prediction Sets (Romano et al., 2020) as zero-penalty RAPS."""

    def __init__(self, randomized: bool = False, seed: int | None = None):
        super().__init__(k_reg=1, penalty=0.0, randomized=randomized, seed=seed)


def select_raps_parameters(
    tune_probs,
    tune_y,
    alpha: float = 0.1,
    k_grid=(1, 2, 3, 5),
    penalty_grid=(0.001, 0.005, 0.01, 0.02, 0.05),
    randomized: bool = False,
    seed: int = 42,
):
    """Select RAPS (k_reg, penalty) strictly within a non-conformal tuning split (e.g. calibration_temperature)."""
    probs = probability_matrix(tune_probs)
    y = targets(tune_y, probs.shape)
    if len(y) < 4:
        raise ValueError("At least 4 tuning cases are required to split RAPS parameter selection")
    if not k_grid or not penalty_grid:
        raise ValueError("Nonempty k_grid and penalty_grid are required")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    split = len(y) // 2
    fit_idx, eval_idx = perm[:split], perm[split:]
    n_fit, n_eval = int(len(fit_idx)), int(len(eval_idx))
    target_floor = 1.0 - float(alpha) - (1.0 / max(n_eval, 1))

    candidates = []
    for k_reg in k_grid:
        for penalty in penalty_grid:
            scorer = RAPSScore(k_reg=int(k_reg), penalty=float(penalty), randomized=randomized, seed=seed)
            conformal = SplitConformal.fit(probs[fit_idx], y[fit_idx], alpha=alpha, score=scorer)
            member = conformal.predict(probs[eval_idx], score=scorer)
            sizes = member.sum(axis=1)
            coverage = float(member[np.arange(n_eval), y[eval_idx]].mean())
            mean_size = float(sizes.mean())
            empty_rate = float(np.mean(sizes == 0))
            candidates.append({
                "k_reg": int(k_reg),
                "penalty": float(penalty),
                "eval_coverage": coverage,
                "eval_mean_set_size": mean_size,
                "eval_empty_set_rate": empty_rate,
            })

    feasible = [c for c in candidates if c["eval_coverage"] >= target_floor]
    if feasible:
        best = min(
            feasible,
            key=lambda c: (c["eval_empty_set_rate"] > 0.0, c["eval_mean_set_size"], c["penalty"], -c["k_reg"]),
        )
    else:
        best = max(
            candidates,
            key=lambda c: (c["eval_coverage"], -c["eval_mean_set_size"], -c["penalty"], c["k_reg"]),
        )

    return {
        **best,
        "n_fit": n_fit,
        "n_eval": n_eval,
        "alpha": float(alpha),
        "randomized": bool(randomized),
        "seed": int(seed),
    }


@dataclass(frozen=True)
class SplitConformal:
    alpha: float
    rank: int
    n_calibration: int
    threshold: float

    @classmethod
    def fit(cls, calibration_probs, y, alpha=.1, score: NonconformityScore = lac):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        probs = probability_matrix(calibration_probs)
        y = targets(y, probs.shape)
        matrix = np.asarray(score(probs))
        if matrix.shape != probs.shape or not np.isfinite(matrix).all():
            raise ValueError("Invalid nonconformity scores")
        observed = matrix[np.arange(len(y)), y]
        n = len(observed)
        rank = ceil((n + 1) * (1 - Fraction(str(alpha))))
        threshold = np.inf if rank > n else np.partition(observed, rank - 1)[rank - 1]
        return cls(float(alpha), rank, n, float(threshold))

    def predict(self, probs, score: NonconformityScore = lac):
        probs = probability_matrix(probs)
        matrix = np.asarray(score(probs))
        if matrix.shape != probs.shape or not np.isfinite(matrix).all():
            raise ValueError("Invalid nonconformity scores")
        return matrix <= self.threshold

    def to_dict(self):
        return {"alpha": self.alpha, "order_statistic_rank": self.rank,
                "n_calibration": self.n_calibration,
                "threshold": self.threshold if np.isfinite(self.threshold) else None,
                "threshold_is_infinite": bool(np.isposinf(self.threshold))}


def set_metrics(member, y, strata):
    member = np.asarray(member)
    if member.ndim != 2 or member.dtype.kind != "b" or not len(member):
        raise ValueError("Expected a nonempty boolean membership matrix")
    y = targets(y, member.shape)
    if len(strata) != member.shape[1]:
        raise ValueError("Expected one frequency stratum per class")
    hits = member[np.arange(len(y)), y]
    size = member.sum(axis=1)
    assigned = np.asarray(strata)[y]
    by_frequency = {}
    for stratum in sorted(set(strata)):
        selected = assigned == stratum
        by_frequency[stratum] = {
            "n": int(selected.sum()),
            "coverage": float(hits[selected].mean()) if selected.any() else None,
            "mean_set_size": float(size[selected].mean()) if selected.any() else None,
        }
    return {"empirical_coverage": float(hits.mean()), "mean_set_size": float(size.mean()),
            "singleton_rate": float(np.mean(size == 1)),
            "empty_set_rate": float(np.mean(size == 0)),
            "full_set_rate": float(np.mean(size == member.shape[1])),
            "by_train_frequency": by_frequency}
