import numpy as np


def risk_coverage(correct, confidence):
    correct = np.asarray(correct)
    confidence = np.asarray(confidence, dtype=float)
    if (correct.ndim != 1 or not len(correct) or confidence.shape != correct.shape
            or not np.isfinite(confidence).all() or not np.isin(correct, (0, 1)).all()):
        raise ValueError("Expected aligned binary outcomes and finite confidence")
    order = np.argsort(-confidence, kind="stable")
    ordered_scores = confidence[order]
    ends = np.r_[np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1, len(order)]
    coverage = ends / len(order)
    risk = np.cumsum(1 - correct[order].astype(int))[ends - 1] / ends
    aurc = np.dot(np.diff(np.r_[0.0, coverage]), risk)
    return {"coverage": coverage.tolist(), "risk": risk.tolist(), "aurc": float(aurc)}


def singleton_policy(correct, member):
    keep = member.sum(axis=1) == 1
    return {"coverage": float(keep.mean()), "retained": int(keep.sum()),
            "risk": float(1 - np.mean(np.asarray(correct)[keep])) if keep.any() else None}
