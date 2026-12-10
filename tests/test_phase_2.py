"""
Correctness tests for the Phase 2 extensions.

Run: pytest tests/test_phase_2.py -q
"""
import numpy as np
import pytest

from student_project.phase2 import (FeatureSelector, MLPClassifier, RFModel, Selected,
                                    StackingClassifier, forest_importance, load_full)
from student_project.student_project import RandomForest


@pytest.fixture(scope="module")
def data():
    X, y = load_full()
    return X.to_numpy(), y


def test_full_dataset_used(data):
    X, y = data
    assert X.shape[0] == 395, "Phase 2 must use the full dataset"
    assert not {"G1", "G2", "G3", "at_risk"} & set(load_full()[0].columns), "grade/label leakage"


# ---------------- MLP ----------------
def test_mlp_backprop_matches_numerical_gradient():
    """Analytic gradients from _backward must match central finite differences."""
    rng = np.random.default_rng(0)
    X = rng.random((12, 5))
    y = rng.integers(0, 2, 12).astype(float)
    net = MLPClassifier(hidden=(4, 3), l2=0.01, dropout=0.0)
    params = net._init([5, 4, 3, 1], rng)
    w_pos = 2.0
    p, acts, masks = net._forward(params, X)
    grads = net._backward(params, acts, masks, p, y, w_pos)
    eps = 1e-6
    for li, (W, b) in enumerate(params):
        for arr, g in ((W, grads[li][0]), (b, grads[li][1])):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + eps
                lp = net._loss(params, X, y, w_pos)
                arr[idx] = old - eps
                lm = net._loss(params, X, y, w_pos)
                arr[idx] = old
                num = (lp - lm) / (2 * eps)
                assert abs(num - g[idx]) < 1e-6, f"layer {li} grad mismatch at {idx}: {num} vs {g[idx]}"


def test_mlp_learns_separable_problem():
    rng = np.random.default_rng(1)
    X = rng.random((200, 4))
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    m = MLPClassifier(hidden=(8,), l2=1e-4, dropout=0.0, n_ensemble=1, random_state=0).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.9


def test_mlp_output_shapes_and_range(data):
    X, y = data
    m = MLPClassifier(n_ensemble=2, max_epochs=20).fit(X[:300], y[:300])
    p = m.predict_proba(X[300:])
    assert p.shape == (95, 2)
    assert np.allclose(p.sum(axis=1), 1) and p.min() >= 0 and p.max() <= 1
    assert len(m.networks_) == 2


def test_mlp_is_deterministic(data):
    X, y = data
    a = MLPClassifier(n_ensemble=1, max_epochs=10, random_state=3).fit(X, y).predict_proba(X)
    b = MLPClassifier(n_ensemble=1, max_epochs=10, random_state=3).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)


# ---------------- Feature selection ----------------
def test_forest_importance_finds_informative_feature():
    rng = np.random.default_rng(2)
    X = rng.random((300, 6))
    y = (X[:, 3] > 0.5).astype(int)
    rf = RandomForest(n_estimators=20, max_depth=3, max_features="sqrt", random_state=0).fit(X, y)
    imp = forest_importance(rf, 6)
    assert np.isclose(imp.sum(), 1) and np.argmax(imp) == 3


@pytest.mark.parametrize("method", ["forest", "mi"])
def test_selector_keeps_k_columns(data, method):
    X, y = data
    s = FeatureSelector(k=16, method=method).fit(X, y)
    assert len(s.support_) == 16 and s.transform(X).shape == (395, 16)


def test_selection_is_fit_on_training_fold_only(data):
    """Selected must choose features from the data it is fit on, not the test rows."""
    X, y = data
    m = Selected(FeatureSelector(16, "forest", 0), RFModel(0, n_estimators=10))
    m.fit(X[:200], y[:200])
    ref = FeatureSelector(16, "forest", 0).fit(X[:200], y[:200]).support_
    assert np.array_equal(m.selector.support_, ref)


# ---------------- Stacking ----------------
def test_stacking_uses_out_of_fold_predictions(data):
    X, y = data
    st = StackingClassifier({"RF": lambda s: RFModel(s, n_estimators=10),
                             "MLP": lambda s: MLPClassifier(n_ensemble=1, max_epochs=30, random_state=s)},
                            cv=5, random_state=0).fit(X, y)
    assert st.oof_.shape == (395, 2)
    # In-sample RF probabilities are far more confident than out-of-fold ones;
    # the meta-learner must be trained on the latter.
    in_sample = st.bases_["RF"].predict_proba(X)[:, 1]
    assert not np.allclose(st.oof_[:, 0], in_sample)
    p = st.predict_proba(X[:10])
    assert p.shape == (10, 2) and np.allclose(p.sum(axis=1), 1)
