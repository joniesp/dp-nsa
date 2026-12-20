"""Revision options: the tracer is passive, and the data-driven shrinkage
matches scikit-learn."""
import numpy as np
import pytest


def _data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 8)).astype(np.float32)
    y = (rng.random(600) < 0.1).astype(int)
    X[y == 1] += 2.0
    return X, y


def test_trace_does_not_change_the_model():
    pytest.importorskip("torch")
    from dpnsa.ensemble import NSARepV23Ensemble
    X, y = _data()
    kw = dict(d_in=8, n_estimators=1, k=3, epochs=3, bs=64, device="cpu", seed_start=3,
              refit_every=5)
    a = NSARepV23Ensemble(**kw).fit(X, y).score(X)
    m = NSARepV23Ensemble(**kw, trace=True).fit(X, y)
    np.testing.assert_array_equal(a, m.score(X))
    assert len(m.traces[0]) > 3


@pytest.mark.parametrize("method", ["lw", "oas"])
def test_shrinkage_matches_sklearn(method):
    torch = pytest.importorskip("torch")
    from sklearn.covariance import ledoit_wolf_shrinkage, OAS
    from dpnsa.core import shrinkage_intensity
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(40, 16)) @ rng.normal(size=(16, 16))
    ref = ledoit_wolf_shrinkage(Z) if method == "lw" else OAS().fit(Z).shrinkage_
    assert abs(shrinkage_intensity(torch.tensor(Z), method) - ref) < 1e-8
