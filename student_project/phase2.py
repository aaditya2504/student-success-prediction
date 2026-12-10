"""Phase 2: neural network, feature selection, stacking, and the evaluation harness."""

import numpy as np
import pandas as pd

from .student_project import ROOT, RandomForest, load_data, preprocess_data, train_gb_pipeline


def load_full():
    df = preprocess_data(load_data(ROOT / "datasets" / "student-mat.csv"))
    return df.drop(columns="at_risk"), df["at_risk"].to_numpy()


class MLPClassifier:
    """
    Feed-forward network for binary classification, trained with Adam.

    Hidden layers use ReLU and inverted dropout; the output is a sigmoid.
    The loss is binary cross-entropy with the positive class weighted by
    neg/pos (class_weight="balanced") plus L2 on the weights. A stratified
    slice of the training data drives early stopping. n_ensemble networks
    with different seeds are averaged to reduce variance.
    """

    def __init__(self, hidden=(32, 16), lr=1e-3, l2=0.03, dropout=0.3,
                 batch_size=32, max_epochs=400, patience=30, val_fraction=0.2,
                 class_weight="balanced", n_ensemble=5, random_state=42):
        self.hidden = tuple(hidden)
        self.lr = lr
        self.l2 = l2
        self.dropout = dropout
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.class_weight = class_weight
        self.n_ensemble = n_ensemble
        self.random_state = random_state

    @staticmethod
    def _init(sizes, rng):
        # He initialisation
        return [(rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b))
                for a, b in zip(sizes[:-1], sizes[1:])]

    def _forward(self, params, X, rng=None):
        # dropout is only applied when an rng is passed, i.e. during training
        acts, masks = [X], []
        h = X
        for i, (W, b) in enumerate(params):
            z = h @ W + b
            if i == len(params) - 1:
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                return p.ravel(), acts, masks
            h = np.maximum(z, 0.0)
            m = None
            if rng is not None and self.dropout > 0:
                m = (rng.random(h.shape) >= self.dropout) / (1.0 - self.dropout)
                h = h * m
            masks.append(m)
            acts.append(h)

    def _loss(self, params, X, y, w_pos):
        p, _, _ = self._forward(params, X)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        bce = -np.mean(w_pos * y * np.log(p) + (1 - y) * np.log(1 - p))
        return bce + 0.5 * self.l2 * sum(np.sum(W * W) for W, _ in params)

    def _backward(self, params, acts, masks, p, y, w_pos):
        n = len(y)
        # gradient of weighted BCE w.r.t. the pre-sigmoid output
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
        beta1, beta2, eps, t = 0.9, 0.999, 1e-8, 0

        best_loss, best_params, wait = np.inf, params, 0
        for epoch in range(self.max_epochs):
            order = rng.permutation(len(yt))
            for start in range(0, len(order), self.batch_size):
                batch = order[start: start + self.batch_size]
                p, acts, masks = self._forward(params, Xt[batch], rng)
                grads = self._backward(params, acts, masks, p, yt[batch], w_pos)
                t += 1
                c1, c2 = 1 - beta1**t, 1 - beta2**t
                updated = []
                for k, ((W, b), (gW, gb)) in enumerate(zip(params, grads)):
                    mW = beta1 * m[k][0] + (1 - beta1) * gW
                    mb = beta1 * m[k][1] + (1 - beta1) * gb
                    vW = beta2 * v[k][0] + (1 - beta2) * gW**2
                    vb = beta2 * v[k][1] + (1 - beta2) * gb**2
                    m[k], v[k] = (mW, mb), (vW, vb)
                    W = W - self.lr * (mW / c1) / (np.sqrt(vW / c2) + eps)
                    b = b - self.lr * (mb / c1) / (np.sqrt(vb / c2) + eps)
                    updated.append((W, b))
                params = updated

            val_loss = self._loss(params, Xv, yv, w_pos)
            if val_loss < best_loss - 1e-5:
                best_loss, wait = val_loss, 0
                best_params = [(W.copy(), b.copy()) for W, b in params]
            else:
                wait += 1
                if wait >= self.patience:
                    break
        return best_params, epoch + 1

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.networks_, self.epochs_ = [], []
        for seed in rng.integers(0, 2**31 - 1, self.n_ensemble):
            params, epochs = self._train_one(X, y, int(seed))
            self.networks_.append(params)
            self.epochs_.append(epochs)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = np.mean([self._forward(net, X)[0] for net in self.networks_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class FeatureSelector:
    """Keep the k features ranked highest by mutual information ("mi") or forest importance ("forest")."""

    def __init__(self, k=15, method="mi", random_state=42):
        self.k = k
        self.method = method
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if self.method == "mi":
            from sklearn.feature_selection import mutual_info_classif
            # the k-NN MI estimate is noisy on small data, so average a few seeds
            self.scores_ = np.mean([
                mutual_info_classif(X, y, discrete_features="auto", random_state=self.random_state + s)
                for s in range(5)], axis=0)
        elif self.method == "forest":
            rf = RandomForest(n_estimators=100, max_depth=6, random_state=self.random_state,
                              max_features="sqrt").fit(X, y)
            self.scores_ = forest_importance(rf, X.shape[1])
        else:
            raise ValueError(f"unknown method: {self.method}")
        k = min(self.k, X.shape[1])
        self.support_ = np.sort(np.argsort(self.scores_)[::-1][:k])
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def forest_importance(rf, n_features):
    """Mean decrease in Gini impurity per feature, normalised to sum to 1."""
    imp = np.zeros(n_features)
    for tree in rf.trees:
        root = tree.tree
        if root["leaf"]:
            continue
        stack = [root]
        while stack:
            node = stack.pop()
            if node["leaf"]:
                continue
            imp[node["feature"]] += node["n"] / root["n"] * node["gain"]
            stack += [node["left"], node["right"]]
    total = imp.sum()
    return imp / total if total > 0 else imp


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
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def fit(self, X, y):
        self.model_ = RandomForest(**self.params).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class Selected:
    """Fit a feature selector on the training data, then the model on the selected columns."""

    def __init__(self, selector, model):
        self.selector = selector
        self.model = model

    def fit(self, X, y):
        self.model.fit(self.selector.fit_transform(X, y), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.selector.transform(X))


class StackingClassifier:
    """
    Stacked generalisation. Each base model's out-of-fold probabilities train a
    logistic regression meta-learner; the bases are then refit on all the data.

    base_factories maps a name to a function seed -> unfitted model.
    """

    def __init__(self, base_factories, cv=5, random_state=42, C=1.0):
        self.base_factories = base_factories
        self.cv = cv
        self.random_state = random_state
        self.C = C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        names = list(self.base_factories)

        Z = np.zeros((len(y), len(names)))
        folds = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        for tr, va in folds.split(X, y):
            for j, name in enumerate(names):
                model = self.base_factories[name](self.random_state).fit(X[tr], y[tr])
                Z[va, j] = model.predict_proba(X[va])[:, 1]

        # C was renamed in newer scikit-learn, so only pass it when it differs from the default
        extra = {} if self.C == 1.0 else {"C": self.C}
        self.meta_ = LogisticRegression(class_weight="balanced", **extra).fit(Z, y)
        self.bases_ = {name: self.base_factories[name](self.random_state).fit(X, y) for name in names}
        self.names_ = names
        self.oof_ = Z
        return self

    def base_probas(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([self.bases_[name].predict_proba(X)[:, 1] for name in self.names_])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self.base_probas(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def evaluate(model_factories, X, y, n_splits=5, n_repeats=5, random_state=42, threshold=0.5, verbose=True):
    """Repeated stratified k-fold; every model gets the same folds so results can be compared pairwise."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        for name, make in model_factories.items():
            p = make(fold).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            pred = (p >= threshold).astype(int)
            rows.append(dict(model=name, fold=fold,
                             f1=f1_score(y[te], pred, zero_division=0),
                             auc=roc_auc_score(y[te], p),
                             recall=recall_score(y[te], pred, zero_division=0),
                             precision=precision_score(y[te], pred, zero_division=0)))
        if verbose:
            print(f"  fold {fold + 1}/{n_splits * n_repeats}", end="\r", flush=True)
    if verbose:
        print()
    return pd.DataFrame(rows)


def summarize(results):
    g = results.groupby("model", sort=False)[["f1", "auc", "recall", "precision"]]
    return g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)


def paired_test(results, a, b, metric="f1"):
    """Mean difference b - a over shared folds, with win/loss counts and a Wilcoxon p-value."""
    from scipy.stats import wilcoxon

    A = results[results.model == a].sort_values("fold")[metric].to_numpy()
    B = results[results.model == b].sort_values("fold")[metric].to_numpy()
    d = B - A
    p = wilcoxon(B, A).pvalue if np.any(d != 0) else 1.0
    return dict(baseline=a, model=b, metric=metric, mean_diff=float(d.mean()),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), folds=len(d), p_value=float(p))
