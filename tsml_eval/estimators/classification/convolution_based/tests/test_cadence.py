"""Tests for the CADENCEClassifier dual-expert estimator."""

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval.estimators.classification.convolution_based import (
    CADENCEClassifier,
)
from tsml_eval.estimators.classification.convolution_based._cadence import (
    _Z_QUANTILES,
    _extract_moment_quant_features,
    _extract_spectral_features,
    _interval_moments_and_cf,
    _safe_validation_split,
)

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("torch", severity="none"),
    reason="skip test if required soft dependency not available",
)


def test_cadence_cornish_fisher_spectral_and_safe_split():
    """Verify Cornish-Fisher moments, 1,701 + 22 feature dimensions, and safe split."""
    rng = np.random.RandomState(42)
    seg = rng.randn(50)
    got = _interval_moments_and_cf(seg, _Z_QUANTILES)
    assert got.shape == (9,)

    mean = np.mean(seg)
    var = np.mean((seg - mean) ** 2)
    std = np.sqrt(var + 1e-8)
    skew = np.clip(np.mean((seg - mean) ** 3) / (var * std + 1e-8), -4.0, 4.0)
    kurt = np.clip(np.mean((seg - mean) ** 4) / (var * var + 1e-8) - 3.0, -2.0, 8.0)
    np.testing.assert_allclose(got[:4], [mean, std, skew, kurt], rtol=1e-12)
    # At z=0 (median, index 2), expansion reduces to -skew / 6
    np.testing.assert_allclose(got[6], mean + std * (-skew / 6.0), rtol=1e-12)

    # Segments with length < 4 return zeros
    np.testing.assert_array_equal(_interval_moments_and_cf(seg[:3], _Z_QUANTILES), 0.0)

    X_2d = rng.randn(6, 128)
    F_mq = _extract_moment_quant_features(X_2d, max_depth=5, n_threads=1)
    F_fft_128 = _extract_spectral_features(X_2d, n_bands=16)
    F_fft_2048 = _extract_spectral_features(rng.randn(6, 2048), n_bands=16)
    assert F_mq.shape == (6, 1701)
    assert F_fft_128.shape == (6, 20)
    assert F_fft_2048.shape == (6, 22)

    # Safe validation split keeps singleton classes in train
    y_sing = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    tr_idx, val_idx = _safe_validation_split(y_sing, val_fraction=0.30, random_state=0)
    assert 7 in tr_idx
    assert 7 not in val_idx
    assert len(set(tr_idx).intersection(set(val_idx))) == 0
    assert set(y_sing[tr_idx]) == {0, 1, 2}


@pytest.mark.parametrize(
    "mode, threshold, expected_decisions",
    [
        ("adaptive", 0.08, {"pure_a", "pure_b", "blend"}),
        ("adaptive", 1.0, {"blend"}),
        ("pure_a", 0.08, {"pure_a"}),
        ("pure_b", 0.08, {"pure_b"}),
        ("fixed_blend", 0.08, {"blend"}),
    ],
)
def test_cadence_routing_modes_and_short_series(mode, threshold, expected_decisions):
    """Test CADENCE routing modes, branch pruning, probabilities, and short series."""
    X, y = make_example_3d_numpy(
        n_cases=18, n_channels=1, n_timepoints=24, n_labels=3, random_state=0
    )
    y = np.array([f"c_{v}" for v in y])

    clf = CADENCEClassifier(
        mode=mode,
        router_threshold=threshold,
        n_kernels=84,
        hydra_groups=2,
        quant_depth=2,
        n_estimators=10,
        random_state=0,
    ).fit(X, y)

    assert clf.decision_ in expected_decisions
    if clf.decision_ == "pure_a":
        assert clf._hydra is None
        assert clf._tree_b is None
    elif clf.decision_ == "pure_b":
        assert clf._mr is None
        assert clf._ridge_a is None

    proba = clf.predict_proba(X)
    assert proba.shape == (18, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    preds = clf.predict(X)
    np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])
    assert clf.predict(X[:1])[0] == preds[0]

    # Very short series (L=3 < 9) pads cleanly
    X_short, y_short = make_example_3d_numpy(
        n_cases=10, n_channels=1, n_timepoints=3, random_state=0
    )
    clf_short = CADENCEClassifier(
        n_kernels=84, hydra_groups=2, quant_depth=1, n_estimators=5, random_state=0
    ).fit(X_short, y_short)
    assert len(clf_short.predict(X_short)) == 10


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"mode": "invalid"},
        {"router_threshold": -0.01},
        {"n_kernels": 42},
        {"hydra_groups": 0},
        {"quant_depth": -1},
        {"n_fft_bands": 0},
        {"n_estimators": 0},
    ],
)
def test_cadence_invalid_params(bad_kwargs):
    """Test invalid CADENCEClassifier parameters raise ValueError."""
    X, y = make_example_3d_numpy(n_cases=10, n_channels=1, random_state=0)
    with pytest.raises(ValueError):
        CADENCEClassifier(**bad_kwargs).fit(X, y)
