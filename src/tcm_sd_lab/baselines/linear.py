from warnings import catch_warnings, simplefilter

from joblib import Parallel, delayed
import numpy as np
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

MODELS = ("logistic", "svm")


def class_scores(model, features, kind):
    if kind not in MODELS:
        raise ValueError("Unknown baseline")
    scores = np.asarray(model.decision_function(features))
    if scores.ndim == 2:
        return scores
    if kind == "logistic":
        return np.column_stack((np.zeros_like(scores), scores))
    return np.column_stack((-scores, scores))


def _fit_ovr_linear_svc(train_features, train_y, classes, c_value, seed, n_jobs):
    def fit_binary(cls_label):
        binary_y = (train_y == cls_label).astype(np.int32)
        with catch_warnings():
            simplefilter("error", ConvergenceWarning)
            sub = LinearSVC(C=c_value, dual=False, random_state=seed, max_iter=5000, tol=1e-5)
            sub.fit(train_features, binary_y)
        return sub

    subs = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(fit_binary)(cls_label) for cls_label in classes)
    model = LinearSVC(C=c_value, dual=False, random_state=seed, max_iter=5000, tol=1e-5)
    model.classes_ = classes
    model.coef_ = np.vstack([sub.coef_ for sub in subs])
    model.intercept_ = np.concatenate([sub.intercept_ for sub in subs])
    model.n_features_in_ = train_features.shape[1]
    model.n_iter_ = int(max(int(np.max(sub.n_iter_)) for sub in subs))
    return model


def fit_baselines(train_text, train_y, val_text, val_y, regularization, sgd_alpha, seed, n_jobs=1):
    candidates = sorted(set(regularization))
    alphas = sorted(set(sgd_alpha))
    if not candidates or not np.all(np.isfinite(candidates)) or candidates[0] <= 0:
        raise ValueError("C grid requires finite positive values")
    if not alphas or not np.all(np.isfinite(alphas)) or alphas[0] <= 0:
        raise ValueError("SGD alpha grid requires finite positive values")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or (n_jobs < 1 and n_jobs != -1):
        raise ValueError("n_jobs must be -1 or a positive integer")

    def check_memory():
        if psutil.virtual_memory().available < 4 * 2**30:
            raise MemoryError("Less than 4 GiB RAM remains")

    check_memory()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True, dtype=np.float32)
    train_features = vectorizer.fit_transform(train_text)
    val_features = vectorizer.transform(val_text)
    classes = np.unique(train_y)
    trained = {}
    selection = {}
    for name in MODELS:
        best = -1.0
        selection[name] = {"validation_accuracy": {}}
        values = alphas if name == "logistic" else candidates
        for value in values:
            check_memory()
            with catch_warnings():
                simplefilter("error", ConvergenceWarning)
                if name == "logistic":
                    model = SGDClassifier(
                        loss="log_loss",
                        penalty="l2",
                        alpha=value,
                        random_state=seed,
                        max_iter=200,
                        tol=1e-4,
                        average=True,
                        n_jobs=n_jobs,
                    )
                    model.fit(train_features, train_y)
                elif n_jobs == 1 or len(classes) <= 2:
                    model = LinearSVC(C=value, dual=False, random_state=seed, max_iter=5000, tol=1e-5)
                    model.fit(train_features, train_y)
                else:
                    model = _fit_ovr_linear_svc(train_features, train_y, classes, value, seed, n_jobs)
            scores = class_scores(model, val_features, name)
            prediction = model.classes_[scores.argmax(axis=1)]
            accuracy = float(np.mean(prediction == val_y))
            print(f"  [{name}] param={value} val_accuracy={accuracy:.6f}", flush=True)
            selection[name]["validation_accuracy"][str(value)] = accuracy
            if accuracy > best:
                best = accuracy
                trained[name] = model
                selection[name]["selected_alpha" if name == "logistic" else "selected_c"] = value
            check_memory()
    return vectorizer, trained, selection
