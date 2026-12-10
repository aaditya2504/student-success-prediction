# student_project/student_project.py
"""
Student Success Prediction, Phase 1.

Predicts whether a student is at risk of failing (final grade G3 < 10) from
demographic, family, and study-habit features in the UCI Student Performance
dataset. Grade columns G1/G2/G3 are never used as features (no label leakage).

Contents
--------
A. Data loading and EDA helpers
B. Preprocessing + scikit-learn Gradient Boosting pipeline
C. Decision Tree and Random Forest implemented from scratch with NumPy
   (Gini impurity, bootstrap sampling, per-split feature subsampling,
   majority voting, probability estimates for ROC-AUC)
"""

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "at_risk"
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset and return a DataFrame.

    If path is None, search in the order required by the spec:
    student-mat-mini.csv (repo root), datasets/student-mat-mini.csv,
    datasets/student-mat.csv, student-mat.csv.

    The mini file is comma separated and the full UCI file is semicolon
    separated, so the separator is sniffed instead of hard-coded.
    """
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
    return pd.read_csv(path, sep=None, engine="python")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats(df=None):
    """Return mean final grade and median absences."""
    df = load_data() if df is None else df
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations(df=None):
    """Return the correlation matrix of the numeric columns."""
    df = load_data() if df is None else df
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Turn the raw table into a fully numeric, [0,1]-scaled modeling table.

    Steps (order matters):
      1. Build the target at_risk = (G3 < 10) from the raw G3.
      2. Drop G1/G2/G3 and any pre-existing at_risk column (leakage).
      3. Impute: median for numeric, mode for categorical.
      4. One-hot encode categoricals (yes/no columns become a single 0/1).
      5. Min-max scale every feature to [0,1].
    Returns the features plus the at_risk column, in the original row order.
    """
    df = df.copy()
    y = (df["G3"] < 10).astype(int)

    X = df.drop(columns=[c for c in GRADE_COLS + [TARGET] if c in df.columns])

    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = X.columns.difference(num_cols)

    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        mode = X[c].mode(dropna=True)
        X[c] = X[c].fillna(mode.iloc[0] if len(mode) else "missing")

    X = pd.get_dummies(X, columns=list(cat_cols), drop_first=False, dtype=float)
    # Binary categoricals produce two mirror-image columns; keep one.
    for c in cat_cols:
        levels = [col for col in X.columns if col.startswith(f"{c}_")]
        if len(levels) == 2:
            X = X.drop(columns=levels[0])

    X = X.astype(float)
    lo, hi = X.min(), X.max()
    span = (hi - lo).replace(0, 1.0)   # constant columns become 0, not NaN
    X = (X - lo) / span

    X[TARGET] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def build_preprocessor():
    """
    Column-name-agnostic preprocessor: selects columns by dtype so the
    pipeline works on named DataFrames and on unnamed numpy-derived ones.
    """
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
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])


def train_gb_pipeline(X_train=None, y_train=None, random_state=42, **gb_params):
    """
    Fit and return Pipeline([("preprocessor", ...), ("classifier", GradientBoosting)]).

    Defaults are kept small (shallow trees, subsampling) because the training
    sets here are tiny and a default GB overfits them quickly.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline

    if X_train is None or y_train is None:
        df = preprocess_data(load_data())
        X_train, y_train = df.drop(columns=[TARGET]), df[TARGET]

    params = dict(n_estimators=150, learning_rate=0.05, max_depth=2,
                  subsample=0.8, random_state=random_state)
    params.update(gb_params)

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(**params)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _gini(y):
    """Gini impurity 1 - sum p_k^2 of an integer label array."""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p * p)


class DecisionTree:
    """
    CART-style binary classification tree built recursively with Gini impurity.

    Nodes are dicts:
      leaf:     {"leaf": True, "value": majority_class, "proba": P(class=1)}
      internal: {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}
    Rows with x[j] <= t go left.

    max_features: features examined per split (None = all, "sqrt" = sqrt(d),
    int = that many). Random forests pass "sqrt" to decorrelate trees.
    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None

    # ---- training ----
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
        """
        Return (feature, threshold, gain) of the best Gini split, or None.

        Vectorised per feature: sort the column once, take cumulative counts of
        the positive class, and score every split position in one pass. This
        is the same exhaustive midpoint search, in O(n log n) per feature.
        """
        n = len(y)
        parent = _gini(y)
        best = None
        features = self._rng.choice(self.n_features_, self._n_split_features(), replace=False)
        total_pos = y.sum()
        for j in features:
            order = np.argsort(X[:, j], kind="mergesort")
            xs, ys = X[order, j], y[order]
            valid = np.flatnonzero(xs[1:] > xs[:-1])      # split between i and i+1
            if len(valid) == 0:
                continue
            n_left = valid + 1
            pos_left = np.cumsum(ys)[valid]
            n_right = n - n_left
            pos_right = total_pos - pos_left
            p_l = pos_left / n_left
            p_r = pos_right / n_right
            gini_l = 2 * p_l * (1 - p_l)                  # = 1 - p^2 - (1-p)^2
            gini_r = 2 * p_r * (1 - p_r)
            child = (n_left * gini_l + n_right * gini_r) / n
            k = int(np.argmin(child))
            gain = parent - child[k]
            if best is None or gain > best[2]:
                t = (xs[valid[k]] + xs[valid[k] + 1]) / 2.0   # midpoint threshold
                best = (j, t, gain)
        return best

    def _grow(self, X, y, depth):
        stop = (
            len(np.unique(y)) == 1
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        if stop:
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

    # ---- inference ----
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
    Random forest from scratch: bootstrap aggregation (bagging) of DecisionTrees.

    max_features=None (default) searches all features at every split, which is
    the bagging setup the Phase 1 spec describes and is more stable on tiny
    training sets. max_features="sqrt" adds the classic random-forest feature
    subsampling, which decorrelates trees once there is enough data.

    fit:  each tree trains on a bootstrap sample (rows drawn with replacement,
          size sample_size or n) and records its out-of-bag rows.
    predict: majority vote across trees (ties go to class 1, the at-risk
          class, since missing an at-risk student is the costlier error).
    predict_proba: mean of the trees' leaf probabilities, used for ROC-AUC.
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
            idx = rng.integers(0, n, size=m)          # bootstrap: with replacement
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
        """Accuracy on rows each tree never saw (a free validation estimate)."""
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
        all_preds = np.stack([t.predict(X) for t in self.trees])   # (trees, rows)
        ones = all_preds.sum(axis=0)
        return (ones * 2 >= len(self.trees)).astype(int)            # majority vote

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)
