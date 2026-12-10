"""Phase 1: preprocessing, gradient boosting baseline, and a from-scratch random forest."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "at_risk"
GRADE_COLS = ["G1", "G2", "G3"]


def load_data(path=None):
    if path is None:
        candidates = [
            ROOT / "student-mat-mini.csv",
            ROOT / "datasets" / "student-mat-mini.csv",
            ROOT / "datasets" / "student-mat.csv",
            ROOT / "student-mat.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError("No student dataset found in repo root or datasets/.")
    # the mini file uses commas, the full UCI file uses semicolons
    return pd.read_csv(path, sep=None, engine="python")


def summary_stats(df=None):
    df = load_data() if df is None else df
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations(df=None):
    df = load_data() if df is None else df
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """Return numeric features scaled to [0, 1] plus the at_risk label (G3 < 10)."""
    df = df.copy()
    y = (df["G3"] < 10).astype(int)

    # the mini csv already ships with an at_risk column, so drop it with the grades
    X = df.drop(columns=[c for c in GRADE_COLS + [TARGET] if c in df.columns])

    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = X.columns.difference(num_cols)

    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        mode = X[c].mode(dropna=True)
        X[c] = X[c].fillna(mode.iloc[0] if len(mode) else "missing")

    X = pd.get_dummies(X, columns=list(cat_cols), drop_first=False, dtype=float)
    # yes/no columns become two mirror-image dummies; one is enough
    for c in cat_cols:
        levels = [col for col in X.columns if col.startswith(f"{c}_")]
        if len(levels) == 2:
            X = X.drop(columns=levels[0])

    X = X.astype(float)
    lo, hi = X.min(), X.max()
    X = (X - lo) / (hi - lo).replace(0, 1.0)

    X[TARGET] = y.values
    return X


def build_preprocessor():
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    # select by dtype, not name: the tests also pass frames built from bare numpy arrays
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])


def train_gb_pipeline(X_train=None, y_train=None, random_state=42, **gb_params):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline

    if X_train is None or y_train is None:
        df = preprocess_data(load_data())
        X_train, y_train = df.drop(columns=[TARGET]), df[TARGET]

    # shallow trees and subsampling; the default settings overfit a few hundred rows
    params = dict(n_estimators=150, learning_rate=0.05, max_depth=2,
                  subsample=0.8, random_state=random_state)
    params.update(gb_params)

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(**params)),
    ])
    model.fit(X_train, y_train)
    return model


def _gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p * p)


class DecisionTree:
    """
    Binary CART tree using Gini impurity. Nodes are dicts; rows with
    x[feature] <= threshold go left. max_features limits how many features
    are tried per split (None, "sqrt", or an int).
    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self.tree = self._grow(X, y, depth=0)
        return self

    def _n_split_features(self):
        mf = self.max_features
        if mf is None:
            return self.n_features_
        if mf == "sqrt":
            return max(1, int(np.sqrt(self.n_features_)))
        return max(1, min(int(mf), self.n_features_))

    def _leaf(self, y):
        counts = np.bincount(y, minlength=2)
        return {"leaf": True, "value": int(np.argmax(counts)),
                "proba": float(counts[1] / counts.sum())}

    def _best_split(self, X, y):
        # Sort each feature once and use cumulative class counts, so every
        # midpoint threshold is scored in a single vectorised pass.
        n = len(y)
        parent = _gini(y)
        total_pos = y.sum()
        best = None
        features = self._rng.choice(self.n_features_, self._n_split_features(), replace=False)
        for j in features:
            order = np.argsort(X[:, j], kind="mergesort")
            xs, ys = X[order, j], y[order]
            valid = np.flatnonzero(xs[1:] > xs[:-1])
            if len(valid) == 0:
                continue
            n_left = valid + 1
            n_right = n - n_left
            pos_left = np.cumsum(ys)[valid]
            p_l = pos_left / n_left
            p_r = (total_pos - pos_left) / n_right
            gini_l = 2 * p_l * (1 - p_l)
            gini_r = 2 * p_r * (1 - p_r)
            child = (n_left * gini_l + n_right * gini_r) / n
            k = int(np.argmin(child))
            gain = parent - child[k]
            if best is None or gain > best[2]:
                best = (j, (xs[valid[k]] + xs[valid[k] + 1]) / 2.0, gain)
        return best

    def _grow(self, X, y, depth):
        if (len(np.unique(y)) == 1
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._leaf(y)
        split = self._best_split(X, y)
        if split is None or split[2] <= 0:
            return self._leaf(y)
        j, t, gain = split
        left = X[:, j] <= t
        return {"leaf": False, "feature": int(j), "threshold": float(t),
                "n": int(len(y)), "gain": float(gain),
                "left": self._grow(X[left], y[left], depth + 1),
                "right": self._grow(X[~left], y[~left], depth + 1)}

    def _walk(self, x):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._walk(x)["value"] for x in X], dtype=int)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = np.array([self._walk(x)["proba"] for x in X])
        return np.column_stack([1 - p1, p1])


class RandomForest:
    """
    Bagged decision trees with majority voting. max_features=None uses plain
    bagging, which held up better than "sqrt" on the small training sets here.
    """

    def __init__(self, n_estimators=10, max_depth=None, sample_size=None,
                 random_state=42, max_features=None, min_samples_split=2):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.trees = []
        self.bootstrap_indices_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = len(y)
        m = n if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)

        self.trees, self.bootstrap_indices_ = [], []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=m)
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                max_features=self.max_features,
                                random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
            self.bootstrap_indices_.append(idx)
        self.oob_score_ = self._oob_accuracy(X, y)
        return self

    def _oob_accuracy(self, X, y):
        votes = np.zeros((len(y), 2))
        for tree, idx in zip(self.trees, self.bootstrap_indices_):
            oob = np.setdiff1d(np.arange(len(y)), idx)
            if len(oob):
                votes[oob, tree.predict(X[oob])] += 1
        seen = votes.sum(axis=1) > 0
        if not seen.any():
            return None
        return float(np.mean(np.argmax(votes[seen], axis=1) == y[seen]))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        ones = np.stack([t.predict(X) for t in self.trees]).sum(axis=0)
        # ties go to at-risk: missing a struggling student costs more than a false alarm
        return (ones * 2 >= len(self.trees)).astype(int)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)
