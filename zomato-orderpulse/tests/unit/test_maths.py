import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

from orderpulse.evaluation.drift import psi
from orderpulse.evaluation.model_eval import best_cost_threshold, cost_per_1000
from orderpulse.features.geo import cosine_similarity, haversine_km, l2_normalise
from orderpulse.models.calibration import TemperatureScaler, ece, sigmoid


def test_haversine_reference_values():
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.195, abs=0.01)
    # Delhi -> Mumbai, about 1,150 km
    assert haversine_km(28.6139, 77.2090, 19.0760, 72.8777) == pytest.approx(1148, abs=10)


def test_haversine_is_vectorised():
    assert haversine_km(np.zeros(5), np.zeros(5), np.ones(5), np.zeros(5)).shape == (5,)


def test_cosine_matches_sklearn_and_is_dot_of_unit_vectors():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(4, 8)), rng.normal(size=(3, 8))
    np.testing.assert_allclose(cosine_similarity(a, b), sk_cosine(a, b))
    np.testing.assert_allclose(np.linalg.norm(l2_normalise(a), axis=1), 1)
    assert l2_normalise(np.zeros(3)).sum() == 0


def test_temperature_scaling_reduces_ece_for_overconfident_logits():
    rng = np.random.default_rng(2)
    true_logit = rng.normal(size=20000)
    y = rng.random(20000) < sigmoid(true_logit)
    scaler = TemperatureScaler().fit(true_logit * 3, y)
    assert scaler.temperature == pytest.approx(3, rel=0.15)
    assert ece(y, scaler.transform(true_logit * 3)) < ece(y, sigmoid(true_logit * 3))


def test_cost_threshold():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert cost_per_1000(y, p, 0.5) == pytest.approx(35 * 2 / 4 * 1000)
    assert 0.2 < best_cost_threshold(y, p) <= 0.8


def test_psi_detects_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(size=5000)
    assert psi(base, rng.normal(size=5000)) < 0.05
    assert psi(base, rng.normal(1.5, 1, 5000)) > 0.2
