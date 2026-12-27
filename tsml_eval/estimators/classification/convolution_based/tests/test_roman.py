"""Tests for the ROMANClassifier multiscale routing estimator."""

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval.estimators.classification.convolution_based import ROMANClassifier
from tsml_eval.estimators.classification.convolution_based._roman import (
    _choose_s_roman,
    _RomanRoutingOperator,
)


def test_roman_paper_geometry_and_pyramid():
    """Verify exact scale lengths and window counts reported in the ROMAN paper."""
    # FaceFour (L=350, C=1, alpha=0.5): S=2 -> (4, 175), S=3 -> (11, 88)
    s2, len2, win2, lb2 = _choose_s_roman(1, 0.5, 350, 32, s_exact=2)
    assert (s2, len2, win2, lb2) == (2, [350, 175], [3, 1], 175)

    s3, len3, win3, lb3 = _choose_s_roman(1, 0.5, 350, 32, s_exact=3)
    assert (s3, len3, win3, lb3) == (3, [350, 175, 88], [7, 3, 1], 88)

    # Synthetic tasks (L=512, C=1, alpha=0.5): S=4 -> (26, 64) = 15+7+3+1
    s4, len4, win4, lb4 = _choose_s_roman(1, 0.5, 512, 32, s_exact=4)
    assert (s4, sum(win4), lb4) == (4, 26, 64)

    # Speech Commands (L=16000, C=1, alpha=0.5): S=6 -> (120, 500)
    s6, _, win6, lb6 = _choose_s_roman(1, 0.5, 16000, 32, s_exact=6)
    assert (s6, sum(win6), lb6) == (6, 120, 500)

    # Verify odd-length pad-to-even + [1,2,1]/4 edge-replicated filter + decimation
    X_odd = np.array([[[1.0, 3.0, 5.0, 7.0, 9.0]]], dtype=np.float32)
    dec = _RomanRoutingOperator._lowpass_and_decimate_by_2(X_odd)
    # Padded even: [1, 3, 5, 7, 9, 9]; edge-padded: [1, 1, 3, 5, 7, 9, 9, 9]
    # Even outputs: idx 0 -> 1.5, idx 2 -> 5.0, idx 4 -> 8.5
    np.testing.assert_allclose(dec, np.array([[[1.5, 5.0, 8.5]]], dtype=np.float32))


def test_roman_modes_validation_and_relevance():
    """Test ROMAN CV selection, budget/coverage modes, and relevance map."""
    X, y = make_example_3d_numpy(
        n_cases=24, n_channels=2, n_timepoints=140, n_labels=2, random_state=0
    )

    # Automatic 4-fold validation selection over (1, 2, 3)
    clf_cv = ROMANClassifier(
        S=None, candidate_scales=(1, 2, 3), n_kernels=84, random_state=0
    ).fit(X, y)
    assert clf_cv.cv_scores_ is not None
    assert set(clf_cv.cv_scores_.keys()) == {1, 2, 3}
    assert clf_cv.S_ in {1, 2, 3}
    preds = clf_cv.predict(X)
    assert clf_cv.predict(X[:1])[0] == preds[0]

    # Infeasible 4-fold split (< 4 instances in minority class) falls back to S=1
    y_imbal = np.array([0] * 22 + [1] * 2)
    clf_fallback = ROMANClassifier(
        S=None, candidate_scales=(1, 2, 3), n_kernels=84, random_state=0
    ).fit(X, y_imbal)
    assert clf_fallback.cv_scores_ is None
    assert clf_fallback.S_ == 1

    # Budget mode & coverage mode & MultiRocket + map_relevance
    clf_budget = ROMANClassifier(
        max_pseudochannels=10,
        rocket_transform="multirocket",
        n_kernels=84,
        random_state=0,
    ).fit(X, y)
    assert clf_budget.n_pseudochannels_ <= 10
    rel_c, rel_s = clf_budget.map_relevance(np.ones(clf_budget.n_pseudochannels_))
    assert rel_c.shape == (2, 140)
    assert rel_s.shape == (clf_budget.S_, 140)

    clf_cov = ROMANClassifier(
        n_channel_draws=500, min_coverage=20.0, n_kernels=84, random_state=0
    ).fit(X, y)
    assert clf_cov.S_ >= 1

    # Short series (< 9 timepoints) zero-pads cleanly before MiniRocket
    X_short, y_short = make_example_3d_numpy(
        n_cases=12, n_channels=1, n_timepoints=5, random_state=0
    )
    clf_short = ROMANClassifier(S=3, n_kernels=84, random_state=0).fit(X_short, y_short)
    assert clf_short.S_ == 1
    assert len(clf_short.predict(X_short)) == 12


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"S": 0},
        {"alpha": 1.0},
        {"alpha": -0.1},
        {"min_timesteps_per_channel": 0},
        {"S": 2, "max_pseudochannels": 10},
        {"n_channel_draws": 100},
        {"rocket_transform": "rocket"},
        {"normalization": "invalid"},
        {"n_val_folds": 1},
    ],
)
def test_roman_invalid_params(bad_kwargs):
    """Test invalid ROMANClassifier parameters raise ValueError."""
    X, y = make_example_3d_numpy(n_cases=12, n_channels=1, random_state=0)
    with pytest.raises(ValueError):
        ROMANClassifier(n_kernels=84, **bad_kwargs).fit(X, y)
