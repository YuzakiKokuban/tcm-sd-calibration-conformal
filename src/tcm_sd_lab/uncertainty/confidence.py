import numpy as np

from tcm_sd_lab.evaluation.metrics import probability_matrix

from .entropy import predictive_entropy


def confidence_scores(probs, member):
    probs = probability_matrix(probs)
    member = np.asarray(member)
    if member.shape != probs.shape or member.dtype.kind != "b":
        raise ValueError("Prediction sets must align with probabilities")
    top_two = np.partition(probs, -2, axis=1)[:, -2:]
    return {
        "msp": top_two[:, 1],
        "negative_entropy": -predictive_entropy(probs),
        "margin": top_two[:, 1] - top_two[:, 0],
        "negative_set_size": -member.sum(axis=1),
    }
