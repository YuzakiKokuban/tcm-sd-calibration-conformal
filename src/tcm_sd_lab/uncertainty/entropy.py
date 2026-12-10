from scipy.special import xlogy

from tcm_sd_lab.evaluation.metrics import probability_matrix


def predictive_entropy(probs):
    probs = probability_matrix(probs)
    return -xlogy(probs, probs).sum(axis=1)
