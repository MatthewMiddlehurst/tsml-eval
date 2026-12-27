"""Tests for the modernised Arsenal convolutional ensemble regressors."""

import numpy as np
import pytest
from aeon.datasets import load_cardano_sentiment, load_covid_3month
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _PrevalidatedRidgeRegressor,
    _regressor_member_weight,
)
from tsml_eval.estimators.regression.convolution_based import (
    ArsenalEnsembleRegressor,
    MultiHeadArsenalRegressor,
    RDSArsenalRegressor,
    SpecialistArsenalRegressor,
)
from tsml_eval.experiments import get_regressor_by_name, run_regression_experiment
from tsml_eval.utils.tests.test_results_writing import _check_regression_file_format

_HAS_TORCH = _check_soft_dependencies("torch", severity="none")


@pytest.mark.parametrize("n_cases,n_features", [(22, 55), (30, 10)])
def test_prevalidated_ridge_regressor_loocv_exactness(n_cases, n_features):
    """Verify closed-form LOO ridge regression against manual LOO refitting."""
    rng = np.random.RandomState(0)
    X = (
        StandardScaler()
        .fit_transform(rng.randn(n_cases, n_features))
        .astype(np.float32)
    )
    X[:, 0] = -2.0
    y = (3.0 * X[:, 1] - 1.5 * X[:, 2] + 5.0 + 0.15 * rng.randn(n_cases)).astype(
        np.float64
    )

    reg = _PrevalidatedRidgeRegressor().fit(X, y)
    assert reg.mask_[0] and reg.coef_[0] == 0.0

    lam = float(reg.lambda_)
    X_kept = X[:, ~reg.mask_].astype(np.float64)
    sk_full = Ridge(alpha=lam, fit_intercept=True).fit(X_kept, y)
    np.testing.assert_allclose(
        reg.predict(X), sk_full.predict(X_kept), rtol=1e-4, atol=1e-4
    )

    manual_loo = np.zeros(n_cases, dtype=np.float64)
    for i in range(n_cases):
        keep = np.arange(n_cases) != i
        manual_loo[i] = (
            Ridge(alpha=lam, fit_intercept=True)
            .fit(X_kept[keep], y[keep])
            .predict(X_kept[i : i + 1])[0]
        )
    np.testing.assert_allclose(reg.loocv_predictions_, manual_loo, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(
        reg.best_mse_, np.mean((y - reg.loocv_predictions_) ** 2), rtol=1e-5
    )

    X_noise = (
        StandardScaler()
        .fit_transform(rng.randn(n_cases, n_features))
        .astype(np.float32)
    )
    reg_noise = _PrevalidatedRidgeRegressor().fit(X_noise, y)
    assert _regressor_member_weight(reg) > _regressor_member_weight(reg_noise)


def test_prevalidated_ridge_regressor_constant_and_overflow():
    """Verify all-constant feature matrix fallback and float32 overflow guard."""
    X_const = np.ones((10, 5), dtype=np.float32)
    y = np.linspace(1.0, 10.0, 10)
    reg = _PrevalidatedRidgeRegressor().fit(X_const, y)
    np.testing.assert_allclose(reg.predict(X_const), np.full(10, y.mean()), atol=1e-5)

    with pytest.raises(ValueError, match="overflowed float32"):
        _PrevalidatedRidgeRegressor().fit(np.full((10, 4), 1e20, dtype=np.float32), y)


@pytest.mark.parametrize("n_channels", [1, 4])
def test_arsenal_regressors_uv_mv_short_series_and_determinism(n_channels):
    """Verify UV, MV, short L=8 series, train estimates, and determinism."""
    X, y = make_example_3d_numpy(
        n_cases=18,
        n_channels=n_channels,
        n_timepoints=8,
        regression_target=True,
        random_state=0,
    )
    regressors = [
        ArsenalEnsembleRegressor(
            n_estimators=3, n_features_per_member=200, transforms="rmm", random_state=0
        ),
        RDSArsenalRegressor(n_estimators=3, n_features_per_member=250, random_state=0),
        SpecialistArsenalRegressor(
            n_estimators=0, n_features_per_member=250, random_state=0
        ),
        MultiHeadArsenalRegressor(n_passes=1, n_biases_per_view=124, random_state=0),
    ]

    for reg in regressors:
        tr_preds = reg.fit_predict(X, y)
        assert tr_preds.shape == (18,)
        assert np.isfinite(tr_preds).all()

        te_preds = reg.predict(X[:5])
        assert te_preds.shape == (5,)
        assert np.isfinite(te_preds).all()

        clone_reg = type(reg)(**reg.get_params())
        np.testing.assert_allclose(tr_preds, clone_reg.fit_predict(X, y))
        np.testing.assert_allclose(te_preds, clone_reg.predict(X[:5]))

    if _HAS_TORCH:
        reg_h = ArsenalEnsembleRegressor(
            n_estimators=3, n_features_per_member=220, transforms="rmmh", random_state=0
        )
        assert np.isfinite(reg_h.fit_predict(X, y)).all()
        assert np.isfinite(reg_h.predict(X[:4])).all()


@pytest.mark.parametrize(
    "name",
    [
        "Arsenal-PreVal",
        "MultiROCKET-Arsenal",
        "MixArsenal-RMM",
        "MixArsenal-RMM-50",
        "MixArsenal-RMM-100",
        "MixArsenal-RMMH",
        "MixArsenal-RMMH-50",
        "MixArsenal-RMMH-100",
        "RDS-Arsenal",
        "RDS-Arsenal-50",
        "RDS-Arsenal-100",
        "Specialist-Arsenal",
        "Specialist-Arsenal-50",
        "MultiHead-Arsenal",
        "MultiHead-Arsenal-50",
    ],
)
def test_regressor_getter_and_experiment_runner_smoke(name, tmp_path):
    """Verify every canonical regressor name resolves and writes tsml-eval CSVs."""
    if "RMMH" in name and not _HAS_TORCH:
        pytest.skip("torch soft dependency not installed")

    reg = get_regressor_by_name(name, random_state=0)
    if hasattr(reg, "n_features_per_member"):
        reg.set_params(n_features_per_member=160)
        if reg.n_estimators > 12:
            reg.set_params(n_estimators=3)
    elif hasattr(reg, "n_biases_per_view"):
        reg.set_params(n_biases_per_view=124)

    loader = load_cardano_sentiment if "Specialist" in name else load_covid_3month
    X_tr, y_tr = loader(split="train")
    X_te, y_te = loader(split="test")
    X_tr, y_tr = X_tr[:16], y_tr[:16]
    X_te, y_te = X_te[:10], y_te[:10]

    res_dir = str(tmp_path) + "/"
    run_regression_experiment(
        X_tr,
        y_tr,
        X_te,
        y_te,
        reg,
        res_dir,
        regressor_name=name,
        dataset_name="SmokeRegDS",
        resample_id=0,
        build_train_file=True,
    )
    test_csv = f"{res_dir}{name}/Predictions/SmokeRegDS/testResample0.csv"
    train_csv = f"{res_dir}{name}/Predictions/SmokeRegDS/trainResample0.csv"
    _check_regression_file_format(test_csv, num_results_lines=10)
    _check_regression_file_format(train_csv, num_results_lines=16)


def test_regressor_low_amplitude_single_case_and_threading_invariants():
    """Verify microvolt scale (1e-5), single-case invariance, and n_jobs parity."""
    rng = np.random.RandomState(13)
    X_low = rng.randn(16, 3, 18) * 1e-5
    y = rng.randn(16) * 1e-3

    for cls, kw in [
        (
            ArsenalEnsembleRegressor,
            {"n_estimators": 3, "n_features_per_member": 180, "transforms": "rmm"},
        ),
        (RDSArsenalRegressor, {"n_estimators": 3, "n_features_per_member": 200}),
        (SpecialistArsenalRegressor, {"n_estimators": 0, "n_features_per_member": 200}),
        (
            MultiHeadArsenalRegressor,
            {"n_passes": 1, "n_biases_per_view": 124, "combiner": "stack"},
        ),
    ]:
        r1 = cls(n_jobs=1, random_state=5, **kw)
        tr_y1 = r1.fit_predict(X_low, y)
        te_y1 = r1.predict(X_low[:4])
        assert np.isfinite(tr_y1).all() and np.isfinite(te_y1).all()
        np.testing.assert_allclose(r1.predict(X_low[:1]), te_y1[:1], atol=1e-6)

        r_fit = cls(n_jobs=2, random_state=5, **kw).fit(X_low, y)
        np.testing.assert_allclose(r_fit.predict(X_low[:4]), te_y1, atol=1e-5)
