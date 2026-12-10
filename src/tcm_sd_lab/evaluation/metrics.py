import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import precision_recall_fscore_support


def score_matrix(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not len(values) or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty case-by-class matrix")
    return values


def probability_matrix(values):
    values = score_matrix(values)
    if np.any((values < 0) | (values > 1)) or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Each row must be a probability distribution")
    return values


def targets(y, shape):
    y = np.asarray(y)
    if y.shape != (shape[0],) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= shape[1])):
        raise ValueError("Expected one integer class index per row")
    return y


def softmax(scores):
    scores = score_matrix(scores)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def logit_nll(scores, y):
    scores = score_matrix(scores)
    y = targets(y, scores.shape)
    shifted = scores - scores.max(axis=1, keepdims=True)
    return float(np.mean(logsumexp(shifted, axis=1) - shifted[np.arange(len(y)), y]))


def row_nll(probs, y):
    probs = probability_matrix(probs)
    y = targets(y, probs.shape)
    return -np.log(np.maximum(probs[np.arange(len(y)), y], np.finfo(float).tiny))


def classification(scores, y):
    scores = score_matrix(scores)
    y = targets(y, scores.shape)
    order = np.argsort(-scores, axis=1, kind="stable")
    rank = np.argmax(order == y[:, None], axis=1) + 1
    p, r, f, n = precision_recall_fscore_support(
        y, order[:, 0], labels=np.arange(scores.shape[1]), zero_division=0)
    return {
        "accuracy": float(np.mean(rank == 1)),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(np.average(f, weights=n)),
        "top3_accuracy": float(np.mean(rank <= 3)),
        "top5_accuracy": float(np.mean(rank <= 5)),
        "mrr": float(np.mean(1 / rank)),
        "per_class": [{"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                      for a, b, c, d in zip(p, r, f, n, strict=True)],
    }


def reliability_bins(probability, observed, bins=10):
    probability = np.asarray(probability, dtype=float)
    observed = np.asarray(observed)
    if (probability.ndim != 1 or not len(probability) or observed.shape != probability.shape
            or not np.all((probability >= 0) & (probability <= 1))
            or not np.isin(observed, (0, 1)).all() or bins < 1):
        raise ValueError("Invalid probability or outcome vector")
    indices = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], probability, side="right")
    result = []
    for index in range(bins):
        selected = indices == index
        if selected.any():
            result.append({"bin": index, "count": int(selected.sum()),
                           "mean_probability": float(probability[selected].mean()),
                           "observed_frequency": float(observed[selected].mean())})
    return result


def ece(entries):
    weighted = sum(item["count"] * abs(item["mean_probability"] - item["observed_frequency"])
                   for item in entries)
    return weighted / sum(item["count"] for item in entries)


def macro_f1_from_counts(counts):
    counts=np.asarray(counts)
    if counts.ndim!=2 or counts.shape[0]!=counts.shape[1] or counts.shape[0]<2 or np.any(counts<0):raise ValueError('Expected a square confusion matrix')
    true_positive=np.diag(counts)
    denominator=counts.sum(axis=1)+counts.sum(axis=0)
    scores=np.divide(2*true_positive,denominator,out=np.zeros(counts.shape[0],dtype=float),where=denominator>0)
    return float(scores.mean())


def error_analysis(y,predicted,train_counts,labels,bins=(20,100,500)):
    y=np.asarray(y);predicted=np.asarray(predicted);train_counts=np.asarray(train_counts)
    n_classes=len(labels)
    if y.ndim!=1 or not len(y) or predicted.shape!=y.shape or train_counts.shape!=(n_classes,):raise ValueError('Invalid error-analysis inputs')
    if y.dtype.kind not in 'iu' or predicted.dtype.kind not in 'iu' or np.any((y<0)|(y>=n_classes)) or np.any((predicted<0)|(predicted>=n_classes)):raise ValueError('Invalid class index')
    if any(upper<1 for upper in bins) or tuple(sorted(set(bins)))!=tuple(bins):raise ValueError('Invalid frequency bins')
    counts=np.bincount(y*n_classes+predicted,minlength=n_classes*n_classes).reshape(n_classes,n_classes)
    per_class=[]
    for index,label in enumerate(labels):
        support=int(counts[index].sum());predicted_count=int(counts[:,index].sum());tp=int(counts[index,index])
        precision=tp/predicted_count if predicted_count else 0.
        recall=tp/support if support else 0.
        per_class.append({'label':label,'train_support':int(train_counts[index]),'support':support,'predicted_count':predicted_count,
                          'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.})
    strata=[];lower=1
    for position,upper in enumerate((*bins,None)):
        indices=np.flatnonzero((train_counts>=lower)&((train_counts<=upper) if upper is not None else True))
        selected=np.isin(y,indices)
        name=f'{lower}-{upper}' if upper is not None else f'{lower}+'
        strata.append({'name':name,'classes':len(indices),'n':int(selected.sum()),
                       'accuracy':float((predicted[selected]==y[selected]).mean()) if selected.any() else None})
        if upper is not None:lower=upper+1
    pairs=[]
    for true_index,predicted_index in np.argwhere(~np.eye(n_classes,dtype=bool)&(counts>0)):
        pairs.append({'true_label':labels[true_index],'predicted_label':labels[predicted_index],'count':int(counts[true_index,predicted_index])})
    pairs.sort(key=lambda row:(-row['count'],row['true_label'],row['predicted_label']))
    return {'macro_f1':macro_f1_from_counts(counts),'per_class':per_class,'frequency_strata':strata,'confusion_pairs':pairs}


def calibration_metrics(probs, y, bins=10):
    probs = probability_matrix(probs)
    y = targets(y, probs.shape)
    correct = probs.argmax(axis=1) == y
    encoded = y[:, None] == np.arange(probs.shape[1])
    reliability = reliability_bins(probs.max(axis=1), correct, bins)
    classwise = [ece(reliability_bins(probs[:, k], encoded[:, k], bins))
                 for k in range(probs.shape[1])]
    return {
        "nll": float(row_nll(probs, y).mean()),
        "brier": float(np.mean(np.square(probs - encoded).sum(axis=1))),
        "ece": ece(reliability),
        "classwise_ece": float(np.mean(classwise)),
        "ece_by_class": classwise,
        "reliability_bins": reliability,
    }
