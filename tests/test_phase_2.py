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


def test_mlp_backprop_matches_numerical_gradient():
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
    X, y = data
    m = Selected(FeatureSelector(16, "forest", 0), RFModel(0, n_estimators=10))
    m.fit(X[:200], y[:200])
    ref = FeatureSelector(16, "forest", 0).fit(X[:200], y[:200]).support_
    assert np.array_equal(m.selector.support_, ref)


def test_stacking_uses_out_of_fold_predictions(data):
    X, y = data
    st = StackingClassifier({"RF": lambda s: RFModel(s, n_estimators=10),
                             "MLP": lambda s: MLPClassifier(n_ensemble=1, max_epochs=30, random_state=s)},
                            cv=5, random_state=0).fit(X, y)
    assert st.oof_.shape == (395, 2)
    # out-of-fold probabilities should differ from the refit model's in-sample ones
    in_sample = st.bases_["RF"].predict_proba(X)[:, 1]
    assert not np.allclose(st.oof_[:, 0], in_sample)
    p = st.predict_proba(X[:10])
    assert p.shape == (10, 2) and np.allclose(p.sum(axis=1), 1)


def test_partial_fit_learns_from_scratch():
    rng = np.random.default_rng(4)
    X = rng.random((300, 4))
    y = (X[:, 0] > 0.5).astype(int)
    m = MLPClassifier(hidden=(8,), l2=1e-4, dropout=0.0, n_ensemble=1, random_state=0)
    for start in range(0, 300, 30):
        m.partial_fit(X[start:start + 30], y[start:start + 30], epochs=100)
    assert (m.predict(X) == y).mean() > 0.9
    assert m.n_seen_ == 300


def test_partial_fit_warm_starts_from_fit(data):
    X, y = data
    m = MLPClassifier(n_ensemble=2, max_epochs=20, random_state=1).fit(X[:100], y[:100])
    before = m.predict_proba(X[200:])
    m.partial_fit(X[100:100], y[100:100], epochs=0)
    assert np.array_equal(before, m.predict_proba(X[200:])), "zero-epoch update must keep the fitted weights"
    assert m.n_seen_ == 100
    m.partial_fit(X[100:150], y[100:150], epochs=5)
    assert not np.array_equal(before, m.predict_proba(X[200:]))
    assert m.n_seen_ == 150


def test_replay_buffer_is_bounded_reservoir():
    m = MLPClassifier(n_ensemble=1, random_state=0)
    X = np.arange(1000, dtype=float).reshape(-1, 1)
    m.remember(X, np.zeros(1000), capacity=50)
    buf_X, buf_y = m._buffer()
    assert len(buf_y) == 50 and len(np.unique(buf_X)) == 50
    # a uniform sample of 0..999 should not be stuck at the first 50 rows
    assert buf_X.max() > 500


def test_stream_evaluate_shapes(data):
    from student_project.phase2 import stream_evaluate
    X, y = data
    r = stream_evaluate(X, y, seed=0, base=60, batch=128, epochs=2, replay=32,
                        mlp_params=dict(n_ensemble=1, max_epochs=10))
    assert set(r.strategy) == {"static", "online", "replay", "retrain"}
    steps = r.step.max()
    assert steps == 2 and len(r) == 4 * (steps + 1)
    static = r[r.strategy == "static"]
    assert static.auc.nunique() == 1, "the static model must never change"
    final = r[r.step == steps].set_index("strategy").cost
    assert final["online"] < final["replay"] < final["retrain"]


def test_stream_selection_never_sees_test_students(data, monkeypatch):
    from student_project import phase2
    X, y = data
    fitted_rows = []
    original_fit = phase2.FeatureSelector.fit

    def spy(self, Xf, yf):
        fitted_rows.append(np.asarray(Xf).copy())
        return original_fit(self, Xf, yf)

    monkeypatch.setattr(phase2.FeatureSelector, "fit", spy)
    r = phase2.stream_evaluate(X, y, seed=3, base=60, batch=128, epochs=1, replay=16, select_k=8,
                               mlp_params=dict(n_ensemble=1, max_epochs=5))
    assert len(fitted_rows[0]) == 60, "the online models' selector must use the base students only"
    test_size = int(round(0.2 * len(y)))
    assert max(len(rows) for rows in fitted_rows) <= len(y) - test_size
    stream_rows = {tuple(row) for rows in fitted_rows for row in rows}
    from sklearn.model_selection import train_test_split
    _, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=3, stratify=y)
    test_rows = {tuple(row) for row in X[idx_test]}
    stream_only = test_rows - {tuple(row) for i, row in enumerate(X) if i not in set(idx_test)}
    assert not (stream_rows & stream_only), "a selector was fit on held-out test students"
    assert set(r.strategy) == {"static", "online", "replay", "retrain"}


def test_cost_counts_rows_actually_trained_on(data):
    X, y = data
    m = MLPClassifier(n_ensemble=1, max_epochs=3, random_state=0).fit(X[:100], y[:100])
    # 20% of each class is held back for early stopping
    n_val = sum(max(1, int(round(0.2 * (y[:100] == c).sum()))) for c in (0, 1))
    assert m.train_rows_ == 100 - n_val
