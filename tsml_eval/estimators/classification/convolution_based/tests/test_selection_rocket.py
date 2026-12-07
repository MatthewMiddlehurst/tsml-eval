"""Tests for the kernel and feature selection ROCKET classifiers."""

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection.convolution_based import Rocket
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval.estimators.classification.convolution_based import (
    ClassWiseMiniRocketClassifier,
    DetachRocketClassifier,
    DetachRocketEnsembleClassifier,
    POCKETClassifier,
    SRocketClassifier,
    SuperRocketClassifier,
)
from tsml_eval.estimators.classification.convolution_based._cw_minirocket import (
    _detect_knee_channels,
)
from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _prune_rocket_kernels,
    _rocket_transform,
)


def test_prune_rocket_kernels_matches_subset():
    """Test pruned Rocket kernel tuple produces identical features to slicing."""
    X, _ = make_example_3d_numpy(
        n_cases=8, n_channels=3, n_timepoints=30, random_state=0
    )
    rocket = Rocket(n_kernels=15, random_state=0).fit(X)
    full_out = rocket.transform(X)

    mask = np.zeros(15, dtype=bool)
    mask[[1, 4, 7, 13]] = True
    pruned = _prune_rocket_kernels(rocket.kernels, mask)
    pruned_out = _rocket_transform(rocket, X, pruned)

    feat_mask = np.repeat(mask, 2)
    np.testing.assert_array_equal(pruned_out, full_out[:, feat_mask])
    np.testing.assert_array_equal(rocket.transform(X), full_out)


@pytest.mark.parametrize("rocket_transform", ["rocket", "rocket-ppvmax", "minirocket"])
@pytest.mark.parametrize("init_population", ["half_bernoulli", "ones"])
def test_srocket_variants(rocket_transform, init_population):
    """Test SRocketClassifier across transform and initialisation modes."""
    n_kernels = 84 if rocket_transform == "minirocket" else 30
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=2, n_timepoints=25, n_labels=3, random_state=0
    )
    clf = SRocketClassifier(
        n_kernels=n_kernels,
        n_epochs=15,
        pop_size=4,
        init_population=init_population,
        rocket_transform=rocket_transform,
        random_state=0,
    ).fit(X, y)

    assert 1 <= clf.n_selected_kernels_ <= n_kernels
    assert clf.n_selected_kernels_ == int(clf.kernel_mask_.sum())
    preds = clf.predict(X)
    assert len(preds) == len(y)
    assert set(preds) <= set(y)


@pytest.mark.parametrize("rocket_transform", ["rocket", "rocket-ppv", "minirocket"])
@pytest.mark.parametrize("stage2", [True, False])
def test_pocket_variants(rocket_transform, stage2):
    """Test POCKETClassifier across transform modes and Stage 1/2 settings."""
    n_kernels = 84 if rocket_transform == "minirocket" else 30
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=2, n_timepoints=25, n_labels=3, random_state=0
    )
    clf = POCKETClassifier(
        n_kernels=n_kernels,
        remain_ratio=0.4,
        n_iter=15,
        k=[0.1, 1.0],
        stage2=stage2,
        rocket_transform=rocket_transform,
        random_state=0,
    ).fit(X, y)

    expected_max = int(n_kernels * 0.4)
    assert 1 <= clf.n_remaining_kernels_ <= expected_max
    assert clf.k_ in (0.1, 1.0)
    assert (clf.classifier_ is not None) is stage2
    preds = clf.predict(X)
    assert set(preds) <= set(y)


@pytest.mark.parametrize("rocket_transform", ["rocket", "minirocket", "multirocket"])
@pytest.mark.parametrize("set_percentage", [None, 20.0])
def test_detach_rocket_variants(rocket_transform, set_percentage):
    """Test DetachRocketClassifier across transforms and pruning modes."""
    n_kernels = 84 if rocket_transform in ("minirocket", "multirocket") else 30
    X, y = make_example_3d_numpy(
        n_cases=24, n_channels=2, n_timepoints=25, n_labels=3, random_state=0
    )
    clf = DetachRocketClassifier(
        n_kernels=n_kernels,
        set_percentage=set_percentage,
        n_steps=20,
        rocket_transform=rocket_transform,
        random_state=0,
    ).fit(X, y)

    assert 0.0 < clf.retained_ratio_ <= 1.0
    assert int(clf.feature_mask_.sum()) >= 1
    assert set(clf.predict(X)) <= set(y)


def test_detach_rocket_small_imbalanced_fallback():
    """Test DetachRocketClassifier falls back to 10% or 5% when split fails."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(7, 1, 20))
    # Class 2 has only 1 instance so stratified validation split is impossible
    y = np.array([0, 0, 0, 1, 1, 1, 2])

    clf = DetachRocketClassifier(n_kernels=50, n_steps=60, random_state=0).fit(X, y)
    assert clf.retained_ratio_ == pytest.approx(0.10, abs=0.02)
    assert set(clf.predict(X)) <= set(y)

    clf_mr = DetachRocketClassifier(
        n_kernels=84, n_steps=70, rocket_transform="multirocket", random_state=0
    ).fit(X, y)
    assert clf_mr.retained_ratio_ == pytest.approx(0.05, abs=0.015)
    assert set(clf_mr.predict(X)) <= set(y)


@pytest.mark.skipif(
    not _check_soft_dependencies("aeon>=1.6.0", severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("rocket_transform", ["minirocket", "multirocket", "rocket"])
@pytest.mark.parametrize("voting", ["soft", "hard"])
def test_detach_rocket_ensemble_and_channel_relevance(rocket_transform, voting):
    """Test DetachRocketEnsembleClassifier probabilities and channel relevance."""
    rng = np.random.RandomState(0)
    n_cases, n_channels, n_timepoints = 36, 4, 40
    X = rng.normal(0.0, 0.2, size=(n_cases, n_channels, n_timepoints))
    y = np.repeat([0, 1], n_cases // 2)
    # Concentrate discriminative signal solely on channel 0
    t = np.linspace(0, 4 * np.pi, n_timepoints)
    X[y == 1, 0, :] += 3.0 * np.sin(t)
    X[y == 0, 0, :] -= 3.0 * np.sin(t)

    n_kernels = (
        672
        if rocket_transform == "multirocket"
        else (84 if rocket_transform == "minirocket" else 40)
    )
    clf = DetachRocketEnsembleClassifier(
        n_estimators=4,
        n_kernels=n_kernels,
        n_steps=25,
        voting=voting,
        rocket_transform=rocket_transform,
        random_state=0,
    ).fit(X, y)

    probas = clf.predict_proba(X)
    assert probas.shape == (n_cases, 2)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0)
    assert clf.channel_relevance_.shape == (n_channels,)
    assert clf.channel_relevance_.sum() == pytest.approx(1.0)
    # Channel 0 carries the class signal and should receive the largest relevance
    assert int(np.argmax(clf.channel_relevance_)) == 0


@pytest.mark.parametrize("channel_selection", ["ecp", "ecs", None])
@pytest.mark.parametrize("distance", ["euclidean", "dtw"])
def test_classwise_minirocket_channel_selection(channel_selection, distance):
    """Test ClassWiseMiniRocketClassifier local per-class channel selection."""
    rng = np.random.RandomState(0)
    n_cases, n_channels, n_timepoints = 30, 5, 30
    X = rng.normal(0.0, 0.05, size=(n_cases, n_channels, n_timepoints))
    y = np.repeat([0, 1, 2], 10)
    # Make channel k strongly distinguish class k from the others
    X[y == 0, 0, :] += 5.0
    X[y == 1, 1, :] += 5.0
    X[y == 2, 2, :] += 5.0

    clf = ClassWiseMiniRocketClassifier(
        n_kernels=84,
        channel_selection=channel_selection,
        distance=distance,
        random_state=0,
    ).fit(X, y)

    assert len(clf.channels_selected_) == 3
    if channel_selection is None:
        assert all(len(ch) == n_channels for ch in clf.channels_selected_)
    else:
        for k in range(3):
            assert k in clf.channels_selected_[k]
            assert len(clf.channels_selected_[k]) < n_channels

    probas = clf.predict_proba(X)
    assert probas.shape == (n_cases, 3)
    np.testing.assert_allclose(probas.sum(axis=1), 1.0)
    assert np.mean(clf.predict(X) == y) == 1.0


def test_detect_knee_two_channel_fallback():
    """Test elbow detection selects the top channel on two-channel inputs."""
    selected = _detect_knee_channels(np.array([4.2, 0.5]), np.array([1, 0]))
    assert selected == [1]


def test_parameter_validation_errors():
    """Test invalid hyperparameters raise clear ValueErrors."""
    X, y = make_example_3d_numpy(n_cases=10, n_channels=2, random_state=0)

    with pytest.raises(ValueError, match="n_kernels"):
        SRocketClassifier(n_kernels=0).fit(X, y)
    with pytest.raises(ValueError, match="n_epochs"):
        SRocketClassifier(n_epochs=0).fit(X, y)
    with pytest.raises(ValueError, match="pop_size"):
        SRocketClassifier(pop_size=2).fit(X, y)

    with pytest.raises(ValueError, match="n_kernels"):
        POCKETClassifier(n_kernels=0).fit(X, y)
    with pytest.raises(ValueError, match="n_iter"):
        POCKETClassifier(n_iter=0).fit(X, y)
    with pytest.raises(ValueError, match="remain_ratio"):
        POCKETClassifier(remain_ratio=0.0).fit(X, y)

    with pytest.raises(ValueError, match="n_kernels"):
        DetachRocketClassifier(n_kernels=0).fit(X, y)
    with pytest.raises(ValueError, match="set_percentage"):
        DetachRocketClassifier(set_percentage=120).fit(X, y)
    with pytest.raises(ValueError, match="smoothing_points"):
        DetachRocketClassifier(smoothing_points=0).fit(X, y)
    with pytest.raises(ValueError, match="multiclass_type"):
        DetachRocketClassifier(multiclass_type="invalid").fit(X, y)

    if _check_soft_dependencies("aeon>=1.6.0", severity="none"):
        with pytest.raises(ValueError, match="voting"):
            DetachRocketEnsembleClassifier(voting="invalid").fit(X, y)
        with pytest.raises(ValueError, match="n_kernels"):
            DetachRocketEnsembleClassifier(n_kernels=0).fit(X, y)

    with pytest.raises(ValueError, match="n_kernels"):
        ClassWiseMiniRocketClassifier(n_kernels=0).fit(X, y)
    with pytest.raises(ValueError, match="max_dilations_per_kernel"):
        ClassWiseMiniRocketClassifier(max_dilations_per_kernel=0).fit(X, y)
    with pytest.raises(ValueError, match="channel_selection"):
        ClassWiseMiniRocketClassifier(channel_selection="invalid").fit(X, y)


def test_numba_thread_cap_respected(monkeypatch):
    """Test n_jobs=-1 does not exceed a capped NUMBA_NUM_THREADS limit."""
    import numba

    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 1)
    X, y = make_example_3d_numpy(
        n_cases=16, n_channels=2, n_timepoints=15, random_state=0
    )
    for cls in [
        SRocketClassifier,
        POCKETClassifier,
        DetachRocketClassifier,
        DetachRocketEnsembleClassifier,
        ClassWiseMiniRocketClassifier,
        SuperRocketClassifier,
    ]:
        deps = cls.get_class_tag("python_dependencies")
        if deps is not None and not _check_soft_dependencies(deps, severity="none"):
            continue
        clf = cls(**cls._get_test_params(), n_jobs=-1, random_state=0).fit(X, y)
        assert clf._n_jobs == 1
        assert len(clf.predict(X)) == len(y)


@pytest.mark.skipif(
    not _check_soft_dependencies("torch>=2.0", severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("n_channels, n_timepoints", [(1, 6), (1, 35), (3, 35)])
def test_super_rocket_pruned_transform_matches_full(n_channels, n_timepoints):
    """Test pruned MultiRocket schedule matches slicing full MultiRocket exactly."""
    X_tr, y_tr = make_example_3d_numpy(
        n_cases=18,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        n_labels=3,
        random_state=0,
    )
    X_te, _ = make_example_3d_numpy(
        n_cases=7,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        n_labels=3,
        random_state=1,
    )

    clf = SuperRocketClassifier(n_features=1344, k=200, n_epochs=4, random_state=0).fit(
        X_tr, y_tr
    )

    full_te = np.asarray(
        clf._transformer.transform(clf._preprocess_series(X_te)), dtype=np.float32
    )
    pruned_te = clf._transform_selected(X_te)
    np.testing.assert_array_equal(pruned_te, full_te[:, clf.selected_indices_])
    assert clf.predict(X_te[:1])[0] == clf.predict(X_te)[0]

    # NaN values in _preprocess_series are replaced with 0.0 cleanly
    X_nan = X_te.copy()
    X_nan[0, 0, 0] = np.nan
    np.testing.assert_array_equal(
        clf._transform_selected(X_nan),
        np.asarray(
            clf._transformer.transform(clf._preprocess_series(X_nan)), dtype=np.float32
        )[:, clf.selected_indices_],
    )

    # Also verify single-representation schedules (only base or only diff1 selected)
    m0_feat = 4 * 84 * int(np.sum(clf._transformer.parameter[-2]))
    for subset in [
        np.arange(0, 40, dtype=np.intp),
        np.arange(m0_feat, m0_feat + 40, dtype=np.intp),
    ]:
        clf.selected_indices_ = subset
        clf.n_selected_features_ = len(subset)
        clf._prepare_pruned_schedules()
        np.testing.assert_array_equal(clf._transform_selected(X_te), full_te[:, subset])


@pytest.mark.skipif(
    not _check_soft_dependencies("torch>=2.0", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_super_rocket_bilevel_matches_torch_autograd():
    """Test analytic BLAS bi-level step matches explicit PyTorch autograd."""
    import torch
    import torch.nn.functional as F

    from tsml_eval.estimators.classification.convolution_based._super_rocket import (
        _split_train_val_indices,
    )

    rng = np.random.RandomState(4)
    Z_raw = rng.randn(20, 120).astype(np.float32)
    y_ind = np.array([0, 1, 2, 0, 1] * 4, dtype=int)
    target_k = 30

    clf = SuperRocketClassifier(
        n_features=672,
        k=target_k,
        n_epochs=2,
        batch_size=8,
        lr_weight=50.0,
        lr_beta=0.01,
        reg_lambda=0.01,
        n_inner_steps=2,
    )
    clf.n_classes_ = 3
    clf._n_jobs = 1
    got_alpha = clf._learn_indicating_vector(Z_raw, y_ind, target_k, 11, 22)

    # Reference explicit autograd rollout with identical seeds
    mean = Z_raw.mean(axis=0, keepdims=True)
    std = np.where(
        Z_raw.std(axis=0, keepdims=True) == 0.0,
        1.0,
        Z_raw.std(axis=0, keepdims=True),
    )
    Z_norm = np.ascontiguousarray((Z_raw - mean) / std, dtype=np.float32)
    rn = np.maximum(np.linalg.norm(Z_norm, axis=1, keepdims=True), 1e-8)
    Z_norm = np.ascontiguousarray(Z_norm / rn, dtype=np.float32)
    idx_tr, idx_val = _split_train_val_indices(y_ind, 3, 11)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(22)
    Zt = torch.from_numpy(Z_norm[idx_tr])
    yt = torch.from_numpy(y_ind[idx_tr]).long()
    Zv = torch.from_numpy(Z_norm[idx_val])
    yv = torch.from_numpy(y_ind[idx_val]).long()

    H = Z_raw.shape[1]
    p0 = target_k / H
    b0 = float(np.log(p0 / (1.0 - p0)))
    beta = torch.full((H,), b0, dtype=torch.float32, requires_grad=True)
    W = torch.zeros((3, H), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    inv_b = 1.0 / float(min(len(Zt), 8))

    for _ in range(2):
        perm = torch.randperm(len(Zt), generator=gen)
        for start in range(0, len(Zt), 8):
            mb = perm[start : start + 8]
            xt_b, yt_b = Zt[mb], yt[mb]
            xv_b, yv_b = Zv[mb], yv[mb]

            a_det = torch.sigmoid(beta.detach())
            w_prev, b_prev = W, b
            l_step = (
                F.cross_entropy(
                    F.linear(xt_b * a_det, w_prev, b_prev), yt_b, reduction="sum"
                )
                * inv_b
            )
            gw_s, gb_s = torch.autograd.grad(l_step, (w_prev, b_prev))
            w_prev = (w_prev.detach() - 50.0 * gw_s).requires_grad_(True)
            b_prev = (b_prev.detach() - 50.0 * gb_s).requires_grad_(True)

            l_tr = (
                F.cross_entropy(
                    F.linear(xt_b * a_det, w_prev, b_prev), yt_b, reduction="sum"
                )
                * inv_b
            )
            gw, gb = torch.autograd.grad(l_tr, (w_prev, b_prev))
            w_osu = (w_prev.detach() - 50.0 * gw).requires_grad_(True)
            b_osu = (b_prev.detach() - 50.0 * gb).requires_grad_(True)

            a = torch.sigmoid(beta)
            l_val = target_k * (
                F.cross_entropy(F.linear(xv_b * a, w_osu, b_osu), yv_b, reduction="sum")
                * inv_b
            ) + 0.01 * (
                torch.sum(1.0 / (beta * beta + 0.25)) + (torch.sum(a) - target_k) ** 2
            )
            db_dir, vw, vb = torch.autograd.grad(l_val, (beta, w_osu, b_osu))
            eps = 0.01 / torch.sqrt(torch.sum(vw * vw) + torch.sum(vb * vb))
            lp = (
                F.cross_entropy(
                    F.linear(
                        xt_b * torch.sigmoid(beta),
                        w_prev.detach() + eps * vw,
                        b_prev.detach() + eps * vb,
                    ),
                    yt_b,
                    reduction="sum",
                )
                * inv_b
            )
            gp = torch.autograd.grad(lp, beta)[0]
            lm = (
                F.cross_entropy(
                    F.linear(
                        xt_b * torch.sigmoid(beta),
                        w_prev.detach() - eps * vw,
                        b_prev.detach() - eps * vb,
                    ),
                    yt_b,
                    reduction="sum",
                )
                * inv_b
            )
            gm = torch.autograd.grad(lm, beta)[0]
            grad_beta = db_dir - 50.0 * (gp - gm) / (2.0 * eps)
            with torch.no_grad():
                beta -= 0.01 * grad_beta

            a_new = torch.sigmoid(beta.detach())
            for _ in range(2):
                l2 = (
                    F.cross_entropy(F.linear(xt_b * a_new, W, b), yt_b, reduction="sum")
                    * inv_b
                )
                gw2, gb2 = torch.autograd.grad(l2, (W, b))
                with torch.no_grad():
                    W -= 50.0 * gw2
                    b -= 50.0 * gb2

    ref_alpha = torch.sigmoid(beta.detach()).numpy()
    np.testing.assert_allclose(got_alpha, ref_alpha, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not _check_soft_dependencies("torch>=2.0", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_super_rocket_variants_and_edge_cases():
    """Test SuperRocket-Soft, k>=H clamping, small imbalanced split, and bad params."""
    from tsml_eval.experiments import get_classifier_by_name

    for alias in ("SuperRocketClassifier", "SuperRocket", "super-rocket"):
        est = get_classifier_by_name(alias, n_features=672, k=168, random_state=0)
        assert isinstance(est, SuperRocketClassifier)

    rng = np.random.RandomState(0)
    X_imb = rng.normal(size=(7, 2, 15))
    y_imb = np.array(["a", "a", "a", "b", "b", "b", "c"])

    clf_soft = SuperRocketClassifier(
        n_features=672,
        k=168,
        n_epochs=2,
        soft_selection=True,
        reg_lambda=0.0,
        random_state=0,
    ).fit(X_imb, y_imb)
    assert clf_soft.n_selected_features_ == clf_soft.n_candidate_features_ == 672
    assert set(clf_soft.predict(X_imb)) <= set(y_imb)

    clf_all = SuperRocketClassifier(
        n_features=672, k=1000, n_epochs=2, random_state=0
    ).fit(X_imb, y_imb)
    assert clf_all.n_selected_features_ == 672
    assert set(clf_all.predict(X_imb)) <= set(y_imb)

    for bad_kwargs, match in [
        ({"n_features": 500}, "n_features"),
        ({"k": 0}, "k must"),
        ({"max_dilations_per_kernel": 0}, "max_dilations_per_kernel"),
        ({"n_epochs": 0}, "n_epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"lr_weight": 0.0}, "lr_weight"),
        ({"lr_beta": -0.1}, "lr_beta"),
        ({"reg_lambda": -0.01}, "reg_lambda"),
        ({"n_inner_steps": 0}, "n_inner_steps"),
    ]:
        with pytest.raises(ValueError, match=match):
            SuperRocketClassifier(**bad_kwargs).fit(X_imb, y_imb)


@pytest.mark.skipif(
    not _check_soft_dependencies("torch>=2.0", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_super_rocket_reproducibility_and_rng_isolation():
    """Test SuperRocket determinism, global torch RNG isolation, and accuracy."""
    import torch
    from aeon.datasets import load_basic_motions, load_unit_test

    torch.manual_seed(12345)
    expected_next = float(torch.rand(1))

    torch.manual_seed(12345)
    X_tr, y_tr = load_unit_test(split="train")
    X_te, y_te = load_unit_test(split="test")
    clf1 = SuperRocketClassifier(
        n_features=2688, k=336, n_epochs=5, random_state=7
    ).fit(X_tr, y_tr)
    # Global torch RNG state must be untouched by SuperRocketClassifier
    assert float(torch.rand(1)) == expected_next

    clf2 = SuperRocketClassifier(
        n_features=2688, k=336, n_epochs=5, random_state=np.random.RandomState(7)
    )
    assert clf2.get_params()["n_features"] == 2688
    clf_same = SuperRocketClassifier(
        n_features=2688, k=336, n_epochs=5, random_state=7
    ).fit(X_tr, y_tr)
    np.testing.assert_array_equal(clf1.selected_indices_, clf_same.selected_indices_)
    np.testing.assert_array_equal(clf1.predict(X_te), clf_same.predict(X_te))
    assert np.mean(clf1.predict(X_te) == y_te) >= 0.8

    X_bm_tr, y_bm_tr = load_basic_motions(split="train")
    X_bm_te, y_bm_te = load_basic_motions(split="test")
    clf_bm = SuperRocketClassifier(
        n_features=2688, k=336, n_epochs=5, random_state=1
    ).fit(X_bm_tr, y_bm_tr)
    assert np.mean(clf_bm.predict(X_bm_te) == y_bm_te) >= 0.95
