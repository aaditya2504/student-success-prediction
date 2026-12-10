"""
Phase 2 extensions for Student Success Prediction (full UCI dataset).

1. MLPClassifier       : feed-forward neural network written from scratch in
                         NumPy (backprop, Adam, L2, dropout, early stopping,
                         class-weighted loss).
2. FeatureSelector     : supervised feature selection fitted on training folds
                         only (mutual information or forest importance).
3. StackingClassifier  : stacked generalization. Base models GB, RF (scratch)
                         and MLP produce out-of-fold probabilities; a logistic
                         regression meta-learner combines them.
4. Evaluation helpers  : repeated stratified K-fold with paired per-fold scores.

Every learned transform (scaling, selection, meta-learner) is fit on the
training fold only, so validation scores are leakage free.
"""

import numpy as np
import pandas as pd

from .student_project import RandomForest, train_gb_pipeline, load_data, preprocess_data, ROOT


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_full():
    """Full 395-row dataset, preprocessed. Returns (X DataFrame, y array)."""
    df = preprocess_data(load_data(ROOT / "datasets" / "student-mat.csv"))
    return df.drop(columns="at_risk"), df["at_risk"].to_numpy()


# ---------------------------------------------------------------------------
# 1. Neural network from scratch
# ---------------------------------------------------------------------------
class MLPClassifier:
    """
    Binary MLP: input -> [Dense -> ReLU -> Dropout] x L -> Dense -> sigmoid.

    Loss: class-weighted binary cross entropy + L2 on weights.
        L = -mean( w_pos * y log p + (1 - y) log(1 - p) ) + (l2/2) sum ||W||^2
    w_pos = (#neg / #pos) when class_weight="balanced", so the minority
    at-risk class is not ignored.

    Training: mini-batch Adam. A stratified slice of the training data
    (val_fraction) is held out; training stops when its loss has not improved
    for `patience` epochs and the best weights are restored.

    n_ensemble > 1 trains that many networks with different seeds and averages
    their probabilities, which reduces the variance of a small-data network.
    """

    def __init__(self, hidden=(32, 16), lr=1e-3, l2=0.03, dropout=0.3,
                 batch_size=32, max_epochs=400, patience=30, val_fraction=0.2,
                 class_weight="balanced", n_ensemble=5, random_state=42):
        self.hidden = tuple(hidden)
        self.lr, self.l2, self.dropout = lr, l2, dropout
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.val_fraction = val_fraction
        self.class_weight = class_weight
        self.n_ensemble = n_ensemble
        self.random_state = random_state

    # ---- single network -------------------------------------------------
    @staticmethod
    def _init(sizes, rng):
        # He initialisation for ReLU layers
        return [(rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b))
                for a, b in zip(sizes[:-1], sizes[1:])]

    def _forward(self, params, X, rng=None):
        """Returns output probabilities and the cache needed for backprop."""
        acts, masks = [X], []
        h = X
        for i, (W, b) in enumerate(params):
            z = h @ W + b
            if i == len(params) - 1:
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                return p.ravel(), acts, masks
            h = np.maximum(z, 0.0)
            if rng is not None and self.dropout > 0:     # inverted dropout
                m = (rng.random(h.shape) >= self.dropout) / (1.0 - self.dropout)
                h = h * m
            else:
                m = None
            masks.append(m)
            acts.append(h)

    def _loss(self, params, X, y, w_pos):
        p, _, _ = self._forward(params, X)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        bce = -np.mean(w_pos * y * np.log(p) + (1 - y) * np.log(1 - p))
        return bce + 0.5 * self.l2 * sum(np.sum(W * W) for W, _ in params)

    def _backward(self, params, acts, masks, p, y, w_pos):
        """Gradients of the loss above with respect to every W and b."""
        n = len(y)
        # dL/dz_out for sigmoid + weighted BCE
        delta = ((w_pos * y + (1 - y)) * p - w_pos * y)[:, None] / n
        grads = [None] * len(params)
        for i in range(len(params) - 1, -1, -1):
            W, _ = params[i]
            grads[i] = (acts[i].T @ delta + self.l2 * W, delta.sum(axis=0))
            if i > 0:
                delta = delta @ W.T
                if masks[i - 1] is not None:
                    delta = delta * masks[i - 1]
                delta = delta * (acts[i] > 0)
        return grads

    def _train_one(self, X, y, seed):
        rng = np.random.default_rng(seed)
        # stratified early-stopping split
        val_idx = []
        for c in (0, 1):
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            val_idx.extend(idx[: max(1, int(round(self.val_fraction * len(idx))))])
        val_mask = np.zeros(len(y), bool)
        val_mask[val_idx] = True
        Xt, yt, Xv, yv = X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]

        w_pos = 1.0
        if self.class_weight == "balanced" and yt.sum() > 0:
            w_pos = (len(yt) - yt.sum()) / yt.sum()

        params = self._init([X.shape[1], *self.hidden, 1], rng)
        m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
        v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0

        best_loss, best_params, wait = np.inf, params, 0
        for epoch in range(self.max_epochs):
            order = rng.permutation(len(yt))
            for s in range(0, len(order), self.batch_size):
                bi = order[s: s + self.batch_size]
                p, acts, masks = self._forward(params, Xt[bi], rng)
                grads = self._backward(params, acts, masks, p, yt[bi], w_pos)
                t += 1
                new = []
                for k, ((W, b), (gW, gb)) in enumerate(zip(params, grads)):
                    mW, mb = m[k]; vW, vb = v[k]
                    mW = b1 * mW + (1 - b1) * gW; mb = b1 * mb + (1 - b1) * gb
                    vW = b2 * vW + (1 - b2) * gW**2; vb = b2 * vb + (1 - b2) * gb**2
                    m[k], v[k] = (mW, mb), (vW, vb)
                    c1, c2 = 1 - b1**t, 1 - b2**t
                    W = W - self.lr * (mW / c1) / (np.sqrt(vW / c2) + eps)
                    b = b - self.lr * (mb / c1) / (np.sqrt(vb / c2) + eps)
                    new.append((W, b))
                params = new
            vl = self._loss(params, Xv, yv, w_pos)
            if vl < best_loss - 1e-5:
                best_loss, best_params, wait = vl, [(W.copy(), b.copy()) for W, b in params], 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        return best_params, epoch + 1

    # ---- public API -----------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        seeds = rng.integers(0, 2**31 - 1, self.n_ensemble)
        self.networks_, self.epochs_ = [], []
        for s in seeds:
            params, epochs = self._train_one(X, y, int(s))
            self.networks_.append(params)
            self.epochs_.append(epochs)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = np.mean([self._forward(net, X)[0] for net in self.networks_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ---------------------------------------------------------------------------
# 2. Feature selection (fit on training data only)
# ---------------------------------------------------------------------------
class FeatureSelector:
    """
    Keep the k features with the highest relevance to at_risk.

    method="mi"     : mutual information I(X_j; y), estimated with sklearn's
                      k-NN estimator (captures non-linear dependence).
    method="forest" : mean decrease in impurity from our scratch RandomForest.
    """

    def __init__(self, k=15, method="mi", random_state=42):
        self.k, self.method, self.random_state = k, method, random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if self.method == "mi":
            from sklearn.feature_selection import mutual_info_classif
            # average a few seeds: the k-NN MI estimator is noisy on small data
            self.scores_ = np.mean([
                mutual_info_classif(X, y, discrete_features="auto", random_state=self.random_state + s)
                for s in range(5)], axis=0)
        elif self.method == "forest":
            rf = RandomForest(n_estimators=100, max_depth=6, random_state=self.random_state,
                              max_features="sqrt").fit(X, y)
            self.scores_ = forest_importance(rf, X.shape[1])
        else:
            raise ValueError(self.method)
        k = min(self.k, X.shape[1])
        self.support_ = np.sort(np.argsort(self.scores_)[::-1][:k])
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def forest_importance(rf, n_features):
    """
    Mean decrease in impurity: each split adds (n_node / n_root) * Gini gain
    to its feature; summed over all trees and normalised to sum to 1.
    """
    imp = np.zeros(n_features)
    for tree in rf.trees:
        root = tree.tree
        if root["leaf"]:
            continue
        n_root = root["n"]
        stack = [root]
        while stack:
            node = stack.pop()
            if node["leaf"]:
                continue
            imp[node["feature"]] += node["n"] / n_root * node["gain"]
            stack += [node["left"], node["right"]]
    s = imp.sum()
    return imp / s if s > 0 else imp


# ---------------------------------------------------------------------------
# Uniform model wrappers (fit/predict_proba on numpy arrays)
# ---------------------------------------------------------------------------
class GBModel:
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = train_gb_pipeline(pd.DataFrame(X), pd.Series(y), random_state=self.random_state)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X))


class RFModel:
    def __init__(self, random_state=42, n_estimators=100, max_depth=6):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def fit(self, X, y):
        self.model_ = RandomForest(**self.kw).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class Selected:
    """Feature selection followed by any model; selection fit on train only."""

    def __init__(self, selector, model):
        self.selector, self.model = selector, model

    def fit(self, X, y):
        self.model.fit(self.selector.fit_transform(X, y), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.selector.transform(X))


# ---------------------------------------------------------------------------
# 3. Stacking
# ---------------------------------------------------------------------------
class StackingClassifier:
    """
    Stacked generalization (Wolpert 1992; AIMA 19.8.3).

    fit:
      1. Split the training data into `cv` stratified folds.
      2. For each fold, train every base model on the other folds and predict
         P(at_risk) on the held-out fold -> out-of-fold matrix Z (n x m).
      3. Train a logistic-regression meta-learner on (Z, y).
      4. Refit every base model on all training data for use at test time.
    predict_proba: base-model probabilities on new data -> meta-learner.
    Using out-of-fold predictions keeps the meta-learner from trusting base
    models that merely memorised the training set.
    """

    def __init__(self, base_factories, cv=5, random_state=42, C=1.0):
        self.base_factories = base_factories   # dict name -> callable(seed) -> model
        self.cv, self.random_state, self.C = cv, random_state, C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        names = list(self.base_factories)
        Z = np.zeros((len(y), len(names)))
        skf = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        for tr, va in skf.split(X, y):
            for j, name in enumerate(names):
                m = self.base_factories[name](self.random_state).fit(X[tr], y[tr])
                Z[va, j] = m.predict_proba(X[va])[:, 1]
        self.meta_ = LogisticRegression(class_weight="balanced", **({} if self.C == 1.0 else {"C": self.C})).fit(Z, y)
        self.bases_ = {n: self.base_factories[n](self.random_state).fit(X, y) for n in names}
        self.names_ = names
        self.oof_ = Z
        return self

    def base_probas(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([self.bases_[n].predict_proba(X)[:, 1] for n in self.names_])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self.base_probas(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def evaluate(model_factories, X, y, n_splits=5, n_repeats=5, random_state=42, threshold=0.5, verbose=True):
    """
    Repeated stratified K-fold. Every model sees exactly the same folds, so
    differences are paired and can be tested fold by fold.
    Returns DataFrame with columns: model, fold, f1, auc, recall, precision.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    rows = []
    for fold, (tr, te) in enumerate(rskf.split(X, y)):
        for name, make in model_factories.items():
            m = make(fold).fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            yp = (p >= threshold).astype(int)
            rows.append(dict(model=name, fold=fold,
                             f1=f1_score(y[te], yp, zero_division=0),
                             auc=roc_auc_score(y[te], p),
                             recall=recall_score(y[te], yp, zero_division=0),
                             precision=precision_score(y[te], yp, zero_division=0)))
        if verbose:
            print(f"  fold {fold + 1}/{n_splits * n_repeats} done", end="\r", flush=True)
    if verbose:
        print()
    return pd.DataFrame(rows)


def summarize(results):
    g = results.groupby("model", sort=False)[["f1", "auc", "recall", "precision"]]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    return out


def paired_test(results, a, b, metric="f1"):
    """Mean difference b - a over the shared folds, Wilcoxon p-value, win rate."""
    from scipy.stats import wilcoxon
    A = results[results.model == a].sort_values("fold")[metric].to_numpy()
    B = results[results.model == b].sort_values("fold")[metric].to_numpy()
    d = B - A
    p = wilcoxon(B, A).pvalue if np.any(d != 0) else 1.0
    return dict(baseline=a, model=b, metric=metric, mean_diff=float(d.mean()),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), folds=len(d), p_value=float(p))
