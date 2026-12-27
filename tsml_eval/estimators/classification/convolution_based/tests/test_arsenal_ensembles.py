"""Tests for the modernised Arsenal convolutional ensemble classifiers."""

import numpy as np
import pytest
from aeon.datasets import load_basic_motions, load_italy_power_demand
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.utils.validation._dependencies import _check_soft_dependencies
from sklearn.preprocessing import StandardScaler

from tsml_eval.estimators.classification.convolution_based import (
    ArsenalEnsembleClassifier,
    MultiHeadArsenalClassifier,
    RDSArsenalClassifier,
    SpecialistArsenalClassifier,
)
from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _classifier_member_weight,
    _PrevalidatedRidgeClassifier,
    _softmax,
)
from tsml_eval.experiments import (
    _get_classifier,
    get_classifier_by_name,
    run_classification_experiment,
)
from tsml_eval.testing.testing_utils import (
    _check_set_method,
    _check_set_method_results,
)
from tsml_eval.utils.tests.test_results_writing import _check_classification_file_format

_HAS_TORCH = _check_soft_dependencies("torch", severity="none")


@pytest.mark.parametrize("n_cases,n_features,n_classes", [(24, 60, 2), (32, 10, 4)])
def test_prevalidated_ridge_classifier_loocv_exactness(n_cases, n_features, n_classes):
    """Verify exact LOO probabilities, log-loss accounting, and zero-var masking."""
    rng = np.random.RandomState(0)
    X = (
        StandardScaler()
        .fit_transform(rng.randn(n_cases, n_features))
        .astype(np.float32)
    )
    X[:, 0] = 7.0
    y = np.array([i % n_classes for i in range(n_cases)], dtype=int)

    clf = _PrevalidatedRidgeClassifier().fit(X, y)
    assert clf.mask_[0]
    assert np.all(clf.coef_[:, 0] == 0.0)

    probas = clf.predict_proba(X)
    assert probas.shape == (n_cases, n_classes)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-5)

    expected_loss = float(-np.log(clf.loocv_proba_[np.arange(n_cases), y]).sum())
    np.testing.assert_allclose(clf.best_loss_, expected_loss, rtol=1e-5)

    Y_bin = np.where(np.eye(n_classes, dtype=np.float32)[y] == 1, 1.0, -1.0).astype(
        np.float32
    )
    target_mean = Y_bin.mean(0)
    Y_c = Y_bin - target_mean
    X_kept = X[:, ~clf.mask_]
    X_aug = np.hstack((np.ones((n_cases, 1), dtype=np.float32), X_kept))
    lam = float(clf.lambda_)
    manual_logits = np.zeros((n_cases, n_classes), dtype=np.float32)
    for i in range(n_cases):
        keep = np.arange(n_cases) != i
        Xi, Yi = X_aug[keep], Y_c[keep]
        w = np.linalg.solve(Xi.T @ Xi + lam * np.eye(Xi.shape[1]), Xi.T @ Yi)
        manual_logits[i] = float(clf.scale_) * (X_aug[i] @ w) + target_mean
    manual_proba = _softmax(manual_logits)
    np.testing.assert_allclose(clf.loocv_proba_, manual_proba, rtol=1e-3, atol=1e-4)


def test_prevalidated_ridge_classifier_single_class_and_overflow():
    """Verify single-class target handling and float32 sum-of-squares overflow guard."""
    rng = np.random.RandomState(1)
    X = rng.randn(12, 8).astype(np.float32)
    y_single = np.full(12, "only_class")
    clf = _PrevalidatedRidgeClassifier().fit(X, y_single)
    assert clf.n_classes_ == 1
    np.testing.assert_array_equal(
        clf.predict_proba(X), np.ones((12, 1), dtype=np.float32)
    )
    np.testing.assert_array_equal(clf.predict(X), y_single)

    X_overflow = np.full((10, 6), 1e20, dtype=np.float32)
    with pytest.raises(ValueError, match="overflowed float32"):
        _PrevalidatedRidgeClassifier().fit(X_overflow, np.array([0, 1] * 5))


def test_nll_skill_weights_and_prior_correction():
    """Verify NLL-skill weighting and monotonic prior_correction minority tilting."""
    rng = np.random.RandomState(4)
    y = np.array([0] * 18 + [1] * 2, dtype=int)
    X_signal = rng.randn(20, 12).astype(np.float32)
    X_signal[:, 0] += 4.0 * (2 * y - 1)
    X_signal = StandardScaler().fit_transform(X_signal).astype(np.float32)

    X_noise = StandardScaler().fit_transform(rng.randn(20, 12)).astype(np.float32)

    h_sig = _PrevalidatedRidgeClassifier().fit(X_signal, y)
    h_noi = _PrevalidatedRidgeClassifier().fit(X_noise, y)
    h_zero = _PrevalidatedRidgeClassifier().fit(np.zeros_like(X_noise), y)
    assert h_zero.scale_ == 0.0
    w_sig = _classifier_member_weight(h_sig, y, weight_metric="nll_skill")
    w_noi = _classifier_member_weight(h_noi, y, weight_metric="nll_skill")
    w_zero = _classifier_member_weight(h_zero, y, weight_metric="nll_skill")
    assert w_sig > w_noi >= w_zero

    X3 = rng.randn(20, 1, 16)
    X3[y == 1, 0, :8] += 3.0
    clf = RDSArsenalClassifier(
        n_estimators=4, n_features_per_member=250, prior_correction=0.0, random_state=0
    ).fit(X3, y)
    p0 = clf.predict_proba(X3)[:, 1].mean()
    clf.prior_correction = 0.5
    p_half = clf.predict_proba(X3)[:, 1].mean()
    clf.prior_correction = 1.0
    p_full = clf.predict_proba(X3)[:, 1].mean()
    assert p0 < p_half < p_full


@pytest.mark.parametrize("n_channels", [1, 4])
@pytest.mark.parametrize("n_labels", [2, 3])
def test_core_arsenal_classifiers_uv_mv_and_short_series(n_channels, n_labels):
    """Verify UV, MV, multiclass, short L=8 series, and train probability estimates."""
    X, y = make_example_3d_numpy(
        n_cases=18,
        n_channels=n_channels,
        n_timepoints=8,
        n_labels=n_labels,
        random_state=0,
    )
    estimators = [
        ArsenalEnsembleClassifier(
            n_estimators=3, n_features_per_member=200, transforms="rmm", random_state=0
        ),
        ArsenalEnsembleClassifier(
            n_estimators=3,
            n_features_per_member=200,
            transforms="multirocket",
            head="ridge",
            random_state=0,
        ),
        ArsenalEnsembleClassifier(
            n_estimators=2,
            n_features_per_member=350,
            transforms=("kgmtp", "hdc-multirocket"),
            random_state=0,
        ),
        RDSArsenalClassifier(n_estimators=3, n_features_per_member=250, random_state=0),
        SpecialistArsenalClassifier(
            n_estimators=0, n_features_per_member=250, random_state=0
        ),
        MultiHeadArsenalClassifier(n_passes=1, n_biases_per_view=124, random_state=0),
    ]

    for est in estimators:
        train_proba = est.fit_predict_proba(X, y)
        assert train_proba.shape == (18, n_labels)
        assert np.isfinite(train_proba).all()
        np.testing.assert_allclose(train_proba.sum(axis=1), 1.0, atol=1e-6)

        test_proba = est.predict_proba(X[:5])
        assert test_proba.shape == (5, n_labels)
        np.testing.assert_allclose(test_proba.sum(axis=1), 1.0, atol=1e-6)
        preds = est.predict(X[:5])
        assert preds.shape == (5,)
        assert np.isin(preds, est.classes_).all()

        if isinstance(est, SpecialistArsenalClassifier):
            expected_panel = 10 if n_channels > 1 else 8
            assert est.n_estimators_ == expected_panel
        if isinstance(est, MultiHeadArsenalClassifier):
            assert est.n_estimators_ == 24


@pytest.mark.skipif(not _HAS_TORCH, reason="torch soft dependency not installed")
@pytest.mark.parametrize("n_channels", [1, 3])
def test_hydra_backed_arsenal_pools(n_channels):
    """Verify Hydra-enabled transform pools ('rmmh' and 'full') on UV and MV series."""
    X, y = make_example_3d_numpy(
        n_cases=16, n_channels=n_channels, n_timepoints=8, n_labels=2, random_state=2
    )
    for pool in ("hydra", "rmmh", "full"):
        clf = ArsenalEnsembleClassifier(
            n_estimators=4,
            n_features_per_member=260,
            transforms=pool,
            random_state=0,
        )
        tr_p = clf.fit_predict_proba(X, y)
        te_p = clf.predict_proba(X)
        assert np.isfinite(tr_p).all() and np.isfinite(te_p).all()
        np.testing.assert_allclose(te_p.sum(axis=1), 1.0, atol=1e-6)


def test_determinism_and_contracting():
    """Verify fixed random_state reproducibility and contract_max limits."""
    X, y = make_example_3d_numpy(
        n_cases=16, n_channels=2, n_timepoints=18, n_labels=2, random_state=3
    )
    for cls, kw in [
        (
            ArsenalEnsembleClassifier,
            {"transforms": "rmm", "n_features_per_member": 180, "n_estimators": 3},
        ),
        (RDSArsenalClassifier, {"n_features_per_member": 220, "n_estimators": 3}),
        (
            SpecialistArsenalClassifier,
            {"n_features_per_member": 220, "n_estimators": 12},
        ),
        (
            MultiHeadArsenalClassifier,
            {"n_biases_per_view": 124, "n_passes": 1, "combiner": "stack"},
        ),
    ]:
        a = cls(random_state=7, **kw)
        b = cls(random_state=7, **kw)
        np.testing.assert_allclose(a.fit_predict_proba(X, y), b.fit_predict_proba(X, y))
        np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))

    c_rds = RDSArsenalClassifier(
        time_limit_in_minutes=1.0,
        contract_max_n_estimators=3,
        n_features_per_member=180,
        random_state=0,
    ).fit(X, y)
    assert c_rds.n_estimators_ <= 3

    c_mh = MultiHeadArsenalClassifier(
        time_limit_in_minutes=1.0,
        contract_max_passes=1,
        n_biases_per_view=124,
        random_state=0,
    ).fit(X, y)
    assert c_mh.n_passes_ == 1 and c_mh.n_estimators_ == 24


@pytest.mark.parametrize(
    "name",
    [
        "Arsenal-PreVal",
        "MultiROCKET-Arsenal-Ridge",
        "MultiROCKET-Arsenal",
        "MixArsenal-RMM",
        "MixArsenal-RMM-50",
        "MixArsenal-RMM-100",
        "MixArsenal-RMMH",
        "MixArsenal-RMMH-50",
        "MixArsenal-RMMH-100",
        "MixArsenal-Full",
        "MixArsenal-Full-50",
        "MixArsenal-Full-100",
        "RDS-Arsenal",
        "RDS-Arsenal-50",
        "RDS-Arsenal-100",
        "Specialist-Arsenal",
        "Specialist-Arsenal-50",
        "MultiHead-Arsenal",
        "MultiHead-Arsenal-50",
    ],
)
def test_classifier_getter_and_experiment_runner_smoke(name, tmp_path):
    """Verify every canonical getter name resolves and writes valid tsml-eval CSVs."""
    if ("RMMH" in name or "Full" in name) and not _HAS_TORCH:
        pytest.skip("torch soft dependency not installed")

    clf = get_classifier_by_name(name, random_state=0)
    if hasattr(clf, "n_features_per_member"):
        clf.set_params(n_features_per_member=160)
        if clf.n_estimators > 12:
            clf.set_params(n_estimators=3)
    elif hasattr(clf, "n_biases_per_view"):
        clf.set_params(n_biases_per_view=124)

    loader = load_basic_motions if "Specialist" in name else load_italy_power_demand
    X_tr, y_tr = loader(split="train")
    X_te, y_te = loader(split="test")
    X_tr, y_tr = X_tr[:16], y_tr[:16]
    X_te, y_te = X_te[:10], y_te[:10]

    res_dir = str(tmp_path) + "/"
    run_classification_experiment(
        X_tr,
        y_tr,
        X_te,
        y_te,
        clf,
        res_dir,
        classifier_name=name,
        dataset_name="SmokeDS",
        resample_id=0,
        build_train_file=True,
    )
    test_csv = f"{res_dir}{name}/Predictions/SmokeDS/testResample0.csv"
    train_csv = f"{res_dir}{name}/Predictions/SmokeDS/trainResample0.csv"
    _check_classification_file_format(test_csv, num_results_lines=10)
    _check_classification_file_format(train_csv, num_results_lines=16)


def test_convolution_classifier_getter_registry():
    """Verify all convolution_based_classifiers aliases and class-name entries."""
    clf_list = []
    clf_dict = {}
    all_names = []
    _check_set_method(
        get_classifier_by_name,
        _get_classifier.convolution_based_classifiers,
        clf_list,
        clf_dict,
        all_names,
    )
    _check_set_method_results(
        clf_dict,
        estimator_name="ConvolutionClassifiers",
        method_name="get_classifier_by_name",
    )


def test_low_amplitude_single_case_and_threading_invariants():
    """Verify microvolt scale (1e-5), single-case invariance, and n_jobs parity."""
    rng = np.random.RandomState(11)
    X_low = rng.randn(16, 3, 18) * 1e-5
    y_many = np.array([f"c{i}" for i in range(15)] + ["c0"])

    for cls, kw in [
        (
            ArsenalEnsembleClassifier,
            {"n_estimators": 3, "n_features_per_member": 180, "transforms": "rmm"},
        ),
        (RDSArsenalClassifier, {"n_estimators": 3, "n_features_per_member": 200}),
        (
            SpecialistArsenalClassifier,
            {"n_estimators": 0, "n_features_per_member": 200},
        ),
        (
            MultiHeadArsenalClassifier,
            {"n_passes": 1, "n_biases_per_view": 124, "combiner": "stack"},
        ),
    ]:
        c1 = cls(n_jobs=1, random_state=5, **kw)
        tr_p1 = c1.fit_predict_proba(X_low, y_many)
        te_p1 = c1.predict_proba(X_low[:4])
        assert np.isfinite(tr_p1).all() and np.isfinite(te_p1).all()
        np.testing.assert_allclose(c1.predict_proba(X_low[:1]), te_p1[:1], atol=1e-5)

        c_fit = cls(n_jobs=2, random_state=5, **kw).fit(X_low, y_many)
        np.testing.assert_allclose(c_fit.predict_proba(X_low[:4]), te_p1, atol=1e-5)
