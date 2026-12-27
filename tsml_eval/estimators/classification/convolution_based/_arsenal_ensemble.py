"""Modernised Arsenal convolutional ensemble classifier and transform pools."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["ArsenalEnsembleClassifier"]

from collections.abc import Sequence

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection import Normalizer
from aeon.transformations.collection.convolution_based import (
    MiniRocket,
    MultiRocket,
    Rocket,
)
from aeon.utils.validation import check_n_jobs
from aeon.utils.validation._dependencies import _check_soft_dependencies
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _apply_prior_correction,
    _apply_series_scaler,
    _channel_scale_anchors,
    _classifier_member_weight,
    _clean_3d_series,
    _combine_weighted_probas,
    _ConfigurableConvBlock,
    _fit_legacy_ridge_classifier,
    _fit_series_scaler,
    _KGSparseScaler,
    _make_fpe_poses,
    _numba_threads,
    _PrevalidatedRidgeClassifier,
    _probas_to_labels,
    _ProgressLogger,
    _resolve_numba_jobs,
    _torch_threads,
    _transform_rocket_fast,
)
from tsml_eval.estimators.classification.convolution_based._hdc_multirocket import (
    _fit_multirocket,
    _transform_multirocket,
)
from tsml_eval.estimators.classification.convolution_based._hdc_utils import HDC_BETAS

_TRANSFORM_PRESETS = {
    "rmm": ("rocket", "minirocket", "multirocket"),
    "rmmh": ("rocket", "minirocket", "multirocket", "hydra"),
    "full": ("rocket", "multirocket", "hydra", "kgmtp", "hdc-multirocket"),
}
_VALID_TRANSFORMS = frozenset(
    {"rocket", "minirocket", "multirocket", "hydra", "kgmtp", "hdc-multirocket"}
)


def _resolve_transform_pool(transforms):
    """Resolve a transform preset string, single name, or sequence into a tuple."""
    if isinstance(transforms, str):
        key = transforms.lower()
        if key in _TRANSFORM_PRESETS:
            return _TRANSFORM_PRESETS[key]
        if key in _VALID_TRANSFORMS:
            return (key,)
        raise ValueError(
            f"Unknown transforms={transforms!r}. Choose from "
            f"{sorted(_VALID_TRANSFORMS | set(_TRANSFORM_PRESETS))}."
        )
    if isinstance(transforms, Sequence) and len(transforms) > 0:
        pool = tuple(str(t).lower() for t in transforms)
        invalid = [t for t in pool if t not in _VALID_TRANSFORMS]
        if invalid:
            raise ValueError(
                f"Invalid transform names {invalid!r}. "
                f"Valid transforms are {sorted(_VALID_TRANSFORMS)}."
            )
        return pool
    raise ValueError(
        "transforms must be a valid transform name, preset string, or non-empty "
        f"sequence, got {transforms!r}."
    )


def _get_oob_indices(subsample, n_cases):
    """Return sorted out-of-bag case indices for a bootstrap draw."""
    in_bag = np.zeros(n_cases, dtype=bool)
    in_bag[subsample] = True
    return np.flatnonzero(~in_bag)


class _ArsenalTransformCache:
    """Per-dataset lazily computed input cache shared across ensemble members."""

    def __init__(self, X):
        self.X_raw = _clean_3d_series(X, min_length=1)
        self._padded = {}
        self._rocket_norm = None
        self._ds_znorm_state = None
        self._ds_znorm_X = None
        self._anchors = None

    def padded(self, min_len):
        """Return ``X_raw`` padded to at least ``min_len`` timepoints."""
        if min_len not in self._padded:
            if self.X_raw.shape[2] < min_len:
                self._padded[min_len] = np.pad(
                    self.X_raw,
                    ((0, 0), (0, 0), (0, min_len - self.X_raw.shape[2])),
                )
            else:
                self._padded[min_len] = self.X_raw
        return self._padded[min_len]

    def rocket_norm(self):
        """Return instance-normalised ``float32`` series padded to length >= 11."""
        if self._rocket_norm is None:
            Xp = self.padded(11)
            self._rocket_norm = (
                Normalizer().fit_transform(Xp).astype(np.float32, copy=False)
            )
        return self._rocket_norm

    def dataset_znorm(self, fit_state=None):
        """Return dataset-channel z-normalised series and fitted scaler state."""
        if fit_state is not None:
            return _apply_series_scaler(self.X_raw, fit_state), fit_state
        if self._ds_znorm_state is None:
            self._ds_znorm_state = _fit_series_scaler(
                self.X_raw, "dataset_channel_znorm"
            )
            self._ds_znorm_X = _apply_series_scaler(self.X_raw, self._ds_znorm_state)
        return self._ds_znorm_X, self._ds_znorm_state

    def anchors(self):
        """Return per-channel ``(mean, std)`` anchors for regression."""
        if self._anchors is None:
            self._anchors = _channel_scale_anchors(self.X_raw)
        return self._anchors


class _ArsenalMemberTransform:
    """Single unsupervised convolutional member transform + feature scaler."""

    def __init__(
        self,
        transform_name,
        n_features_budget,
        with_mean=True,
        is_regression=False,
    ):
        self.transform_name = transform_name
        self.n_features_budget = n_features_budget
        self.with_mean = with_mean
        self.is_regression = is_regression

    def fit_transform(self, cache, rng, n_jobs, torch_jobs=1):
        """Fit member transform and scaler, returning scaled ``float32`` ``Xt``."""
        B = max(16, int(self.n_features_budget))
        seed = int(rng.randint(np.iinfo(np.int32).max))
        t_name = self.transform_name

        if t_name == "rocket":
            if self.is_regression:
                self.rocket_norm_ = bool(rng.rand() < 0.5)
                self.four_features_ = True
                n_kernels = max(1, B // 4)
            else:
                self.rocket_norm_ = True
                self.four_features_ = False
                n_kernels = max(1, B // 2)

            X_in = cache.rocket_norm() if self.rocket_norm_ else cache.padded(11)
            self.model_ = Rocket(
                n_kernels=n_kernels,
                normalise=False,
                n_jobs=n_jobs,
                random_state=seed,
            )._fit(X_in)
            Xt = _transform_rocket_fast(
                self.model_, X_in, n_jobs=n_jobs, four_features=self.four_features_
            )
            if self.is_regression and self.rocket_norm_:
                Xt = np.hstack((Xt, cache.anchors()))
            self.pre_scaler_ = None

        elif t_name == "minirocket":
            X_in = cache.padded(9)
            self.model_ = MiniRocket(
                n_kernels=max(84, B),
                max_dilations_per_kernel=32,
                n_jobs=n_jobs,
                random_state=seed,
            )
            with _numba_threads(n_jobs):
                self.model_._fit(X_in)
                Xt = np.asarray(self.model_._transform(X_in), dtype=np.float32)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))
            self.pre_scaler_ = None

        elif t_name == "multirocket":
            X_in = cache.padded(10)
            self.model_ = MultiRocket(
                n_kernels=max(84, B // 8),
                max_dilations_per_kernel=32,
                n_features_per_kernel=4,
                n_jobs=n_jobs,
                random_state=seed,
            )
            with _numba_threads(n_jobs):
                self.model_._fit(X_in)
                Xt = np.asarray(self.model_._transform(X_in), dtype=np.float32)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))
            self.pre_scaler_ = None

        elif t_name == "hydra":
            from aeon.transformations.collection.convolution_based import (
                HydraTransformer,
            )

            X_in = cache.padded(9)
            n_groups = max(2, int(round(B / 256.0)))
            with _torch_threads(torch_jobs):
                self.model_ = HydraTransformer(
                    n_kernels=8,
                    n_groups=n_groups,
                    n_jobs=torch_jobs,
                    random_state=seed,
                )
                self.model_._fit(X_in)
                raw_out = self.model_._transform(X_in)
            if hasattr(raw_out, "detach"):
                Xt = raw_out.detach().cpu().numpy().astype(np.float32, copy=False)
            else:
                Xt = np.asarray(raw_out, dtype=np.float32)
            self.pre_scaler_ = _KGSparseScaler(signed=False).fit(Xt)
            Xt = self.pre_scaler_.transform(Xt)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "kgmtp":
            branch_budget = max(310, B // 3)
            self.blocks_ = []
            parts = []
            for view in ("raw", "hilbert", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="kg6",
                    view_name=view,
                    n_features_budget=branch_budget,
                    pool_ops=("ppv", "mpv", "lspv", "mipv", "zcr"),
                    include_competing=True,
                    beta=0.0,
                )
                parts.append(blk.fit_transform(cache.X_raw, sub_rng, n_jobs=n_jobs))
                self.blocks_.append(blk)
            Xt = np.hstack(parts)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))
            self.pre_scaler_ = None

        elif t_name == "hdc-multirocket":
            Xn, z_state = cache.dataset_znorm()
            self.ds_znorm_state_ = z_state
            if Xn.shape[2] < 10:
                Xn = np.pad(Xn, ((0, 0), (0, 0), (0, 10 - Xn.shape[2])))
            self.hdc_beta_ = float(HDC_BETAS[1 + rng.randint(len(HDC_BETAS) - 1)])
            with _numba_threads(n_jobs):
                self.hdc_params_, self.hdc_params1_ = _fit_multirocket(
                    Xn,
                    n_kernels=max(84, B // 6),
                    max_dilations_per_kernel=32,
                    seed=seed,
                    n_jobs=n_jobs,
                )
            n_hdc_cols = 84 * int(np.sum(self.hdc_params_[3]))
            fpe_seed = int(rng.randint(np.iinfo(np.int32).max))
            self.hdc_poses_ = _make_fpe_poses(
                n_hdc_cols, Xn.shape[2], self.hdc_beta_, fpe_seed
            )
            with _numba_threads(n_jobs):
                Xt = _transform_multirocket(
                    Xn, self.hdc_params_, self.hdc_params1_, self.hdc_poses_
                )
            self.pre_scaler_ = MinMaxScaler(feature_range=(-1, 1), clip=True).fit(Xt)
            Xt = self.pre_scaler_.transform(Xt).astype(np.float32, copy=False)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))
        else:
            raise ValueError(f"Unsupported transform: {t_name!r}")

        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        self.scaler_ = StandardScaler(with_mean=self.with_mean)
        return self.scaler_.fit_transform(Xt).astype(np.float32, copy=False)

    def transform(self, cache, n_jobs, torch_jobs=1):
        """Transform test data through the fitted member transform and scaler."""
        t_name = self.transform_name

        if t_name == "rocket":
            X_in = cache.rocket_norm() if self.rocket_norm_ else cache.padded(11)
            Xt = _transform_rocket_fast(
                self.model_, X_in, n_jobs=n_jobs, four_features=self.four_features_
            )
            if self.is_regression and self.rocket_norm_:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "minirocket":
            X_in = cache.padded(9)
            with _numba_threads(n_jobs):
                Xt = np.asarray(self.model_._transform(X_in), dtype=np.float32)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "multirocket":
            X_in = cache.padded(10)
            with _numba_threads(n_jobs):
                Xt = np.asarray(self.model_._transform(X_in), dtype=np.float32)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "hydra":
            X_in = cache.padded(9)
            with _torch_threads(torch_jobs):
                raw_out = self.model_._transform(X_in)
            if hasattr(raw_out, "detach"):
                Xt = raw_out.detach().cpu().numpy().astype(np.float32, copy=False)
            else:
                Xt = np.asarray(raw_out, dtype=np.float32)
            Xt = self.pre_scaler_.transform(Xt)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "kgmtp":
            parts = [blk.transform(cache.X_raw, n_jobs=n_jobs) for blk in self.blocks_]
            Xt = np.hstack(parts)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))

        elif t_name == "hdc-multirocket":
            Xn, _ = cache.dataset_znorm(fit_state=self.ds_znorm_state_)
            if Xn.shape[2] < 10:
                Xn = np.pad(Xn, ((0, 0), (0, 0), (0, 10 - Xn.shape[2])))
            poses = self.hdc_poses_
            if Xn.shape[2] > poses.shape[1]:
                poses = np.pad(
                    poses, ((0, 0), (0, Xn.shape[2] - poses.shape[1])), mode="edge"
                )
            with _numba_threads(n_jobs):
                Xt = _transform_multirocket(
                    Xn, self.hdc_params_, self.hdc_params1_, poses
                )
            Xt = self.pre_scaler_.transform(Xt).astype(np.float32, copy=False)
            if self.is_regression:
                Xt = np.hstack((Xt, cache.anchors()))
        else:
            raise ValueError(f"Unsupported transform: {t_name!r}")

        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        return self.scaler_.transform(Xt).astype(np.float32, copy=False)


class ArsenalEnsembleClassifier(BaseClassifier):
    """Modernised Arsenal convolutional ensemble classifier.

    Supports matched-budget single-transform ensembles (``"rocket"``,
    ``"minirocket"``, ``"multirocket"``, ``"hydra"``, ``"kgmtp"``,
    ``"hdc-multirocket"``) and heterogeneous per-member transform pools
    (``"rmm"``, ``"rmmh"``, ``"full"``, or an explicit sequence of transform
    names) paired with calibrated ``_PrevalidatedRidgeClassifier`` soft-probability
    heads and exact leave-one-out negative log-likelihood skill weighting.

    Parameters
    ----------
    n_estimators : int, default=25
        Number of convolutional ensemble members when ``time_limit_in_minutes <= 0``.
    n_features_per_member : int, default=4000
        Target feature budget per ensemble member.
    transforms : str or Sequence[str], default="rocket"
        Single transform name, preset pool (``"rmm"``, ``"rmmh"``, ``"full"``), or
        sequence of transform names sampled uniformly per member.
    head : {"preval", "ridge"}, default="preval"
        Linear head fitted per member: ``"preval"`` uses
        ``StandardScaler(with_mean=True)`` and ``_PrevalidatedRidgeClassifier``;
        ``"ridge"`` uses ``StandardScaler(with_mean=False)`` and ``Arsenal``'s
        hard-voting ``RidgeClassifierCV`` control head.
    weight_power : float or None, default=None
        Exponent applied to member cross-validation skill/accuracy weights.
        Defaults to ``4.0`` when ``head="preval"`` and ``1.0`` when ``head="ridge"``.
    weight_metric : {"nll_skill", "loocv_acc"}, default="nll_skill"
        Member weighting metric when ``head="preval"``.
    prior_correction : float, default=0.0
        Non-negative exponent ``beta`` dividing combined probabilities by
        ``class_prior_ ** prior_correction`` before renormalising.
    time_limit_in_minutes : float, default=0.0
        Optional time contract in minutes overriding ``n_estimators`` when ``> 0``.
    contract_max_n_estimators : int, default=100
        Maximum number of members built under ``time_limit_in_minutes > 0``.
    n_jobs : int, default=1
        Number of threads used for convolutional transforms.
    random_state : int, RandomState instance or None, default=None
        Random seed or generator.
    verbose : int, default=0
        Verbosity level (``0`` silent, ``1`` periodic progress, ``2`` per member).
    """

    _tags = {
        "capability:multivariate": True,
        "capability:train_estimate": True,
        "capability:contractable": True,
        "capability:multithreading": True,
        "algorithm_type": "convolution",
    }

    def __init__(
        self,
        n_estimators=25,
        n_features_per_member=4000,
        transforms="rocket",
        head="preval",
        weight_power=None,
        weight_metric="nll_skill",
        prior_correction=0.0,
        time_limit_in_minutes=0.0,
        contract_max_n_estimators=100,
        n_jobs=1,
        random_state=None,
        verbose=0,
    ):
        self.n_estimators = n_estimators
        self.n_features_per_member = n_features_per_member
        self.transforms = transforms
        self.head = head
        self.weight_power = weight_power
        self.weight_metric = weight_metric
        self.prior_correction = prior_correction
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_n_estimators = contract_max_n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

        super().__init__()

    def _fit(self, X, y):
        self._fit_ensemble(X, y, return_train_probas=False)
        return self

    def _fit_predict_proba(self, X, y) -> np.ndarray:
        return self._fit_ensemble(X, y, return_train_probas=True)

    def _fit_predict(self, X, y) -> np.ndarray:
        probas = self._fit_predict_proba(X, y)
        return _probas_to_labels(probas, self.classes_, self.random_state)

    def _fit_ensemble(self, X, y, return_train_probas=False):
        pool = _resolve_transform_pool(self.transforms)
        if "hydra" in pool:
            _check_soft_dependencies("torch", severity="error")

        head_mode = str(self.head).lower()
        if head_mode not in ("preval", "ridge"):
            raise ValueError(f"Unknown head={self.head!r}. Choose 'preval' or 'ridge'.")
        if self.prior_correction < 0:
            raise ValueError(
                f"prior_correction must be non-negative, got {self.prior_correction}."
            )
        time_limit = float(self.time_limit_in_minutes) * 60.0
        if time_limit <= 0 and self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators}.")
        if time_limit > 0 and self.contract_max_n_estimators < 1:
            raise ValueError(
                "contract_max_n_estimators must be >= 1, "
                f"got {self.contract_max_n_estimators}."
            )

        eff_power = (
            (1.0 if head_mode == "ridge" else 4.0)
            if self.weight_power is None
            else float(self.weight_power)
        )

        self.n_cases_, self.n_channels_, self.n_timepoints_ = X.shape
        self._torch_jobs = check_n_jobs(self.n_jobs)
        self._numba_jobs = _resolve_numba_jobs(self.n_jobs)

        _, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / counts.sum()
        y_ind = np.array([self._class_dictionary[label] for label in y], dtype=int)

        rng = check_random_state(self.random_state)
        oob_rng = (
            check_random_state(self.random_state)
            if (return_train_probas and head_mode == "ridge")
            else None
        )

        cache = _ArsenalTransformCache(X)
        logger = _ProgressLogger(
            cls_name=type(self).__name__,
            verbose=self.verbose,
            n_cases=self.n_cases_,
            n_channels=self.n_channels_,
            n_timepoints=self.n_timepoints_,
            n_jobs=self._numba_jobs,
            target_n=self.n_estimators,
            time_limit_seconds=time_limit,
            contract_max_n=self.contract_max_n_estimators,
            extra=f"transforms={self.transforms}, head={head_mode}",
        )
        logger.start()

        self.estimators_ = []
        self.weights_ = []
        self.member_transforms_ = []
        loocv_probas = []
        oob_records = []

        max_members = (
            self.contract_max_n_estimators if time_limit > 0 else self.n_estimators
        )
        while len(self.estimators_) < max_members:
            if (
                time_limit > 0
                and len(self.estimators_) > 0
                and logger.elapsed() >= time_limit
            ):
                break

            t_name = pool[int(rng.randint(len(pool)))] if len(pool) > 1 else pool[0]
            with_mean = head_mode == "preval" or t_name in (
                "minirocket",
                "hydra",
                "kgmtp",
                "hdc-multirocket",
            )
            member_trf = _ArsenalMemberTransform(
                transform_name=t_name,
                n_features_budget=self.n_features_per_member,
                with_mean=with_mean,
                is_regression=False,
            )
            member_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            Xt = member_trf.fit_transform(
                cache, member_rng, n_jobs=self._numba_jobs, torch_jobs=self._torch_jobs
            )

            if head_mode == "preval":
                clf_head = _PrevalidatedRidgeClassifier().fit(Xt, y)
                w = _classifier_member_weight(
                    clf_head,
                    y_ind,
                    weight_metric=self.weight_metric,
                    weight_power=eff_power,
                )
                if return_train_probas:
                    loocv_probas.append(clf_head.loocv_proba_.copy())
            else:
                if self.n_classes_ == 1:
                    clf_head = None
                    w = 1.0
                    if return_train_probas:
                        oob_records.append(
                            (
                                np.zeros(self.n_cases_, dtype=np.intp),
                                1.0,
                                np.arange(self.n_cases_),
                            )
                        )
                else:
                    clf_head = _fit_legacy_ridge_classifier(Xt, y)
                    w = float(max(1e-6, clf_head.best_score_) ** eff_power)
                    if return_train_probas:
                        sub_rng = check_random_state(
                            int(oob_rng.randint(np.iinfo(np.int32).max))
                        )
                        oob_records.append(
                            self._fit_ridge_oob(Xt, y, with_mean, sub_rng, eff_power)
                        )

            del Xt
            self.estimators_.append((member_trf, clf_head))
            self.weights_.append(w)
            self.member_transforms_.append(t_name)
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        self._weight_sum = float(np.sum(self.weights_))
        logger.finish(self.n_estimators_)

        if not return_train_probas:
            return None

        if self.n_classes_ == 1:
            return np.ones((self.n_cases_, 1), dtype=np.float64)

        if head_mode == "preval":
            return _combine_weighted_probas(
                loocv_probas,
                self.weights_,
                self.n_classes_,
                class_prior=self.class_prior_,
                prior_correction=self.prior_correction,
            )

        return self._aggregate_oob_votes(oob_records)

    def _fit_ridge_oob(self, Xt, y, with_mean, rng, eff_power):
        subsample = rng.choice(self.n_cases_, size=self.n_cases_)
        oob = _get_oob_indices(subsample, self.n_cases_)
        if oob.size == 0 or len(np.unique(y[subsample])) < 2:
            return np.empty(0, dtype=np.intp), 0.0, np.empty(0, dtype=np.intp)
        scaler = StandardScaler(with_mean=with_mean)
        ridge = _fit_legacy_ridge_classifier(
            scaler.fit_transform(Xt[subsample]), y[subsample]
        )
        preds = ridge.predict(scaler.transform(Xt[oob]))
        pred_idx = np.array([self._class_dictionary[p] for p in preds], dtype=np.intp)
        return pred_idx, float(max(1e-6, ridge.best_score_) ** eff_power), oob

    def _aggregate_oob_votes(self, oob_records):
        probas = np.zeros((self.n_cases_, self.n_classes_), dtype=np.float64)
        divisors = np.zeros(self.n_cases_, dtype=np.float64)
        for pred_idx, weight, oob in oob_records:
            if oob.size > 0 and weight > 0:
                probas[oob, pred_idx] += weight
                divisors[oob] += weight
        has_preds = divisors > 0
        probas[~has_preds] = 1.0 / self.n_classes_
        probas[has_preds] /= divisors[has_preds, None]
        return _apply_prior_correction(probas, self.class_prior_, self.prior_correction)

    def _predict_proba(self, X) -> np.ndarray:
        if self.prior_correction < 0:
            raise ValueError(
                f"prior_correction must be non-negative, got {self.prior_correction}."
            )
        if self.n_classes_ == 1:
            return np.ones((X.shape[0], 1), dtype=np.float64)

        cache = _ArsenalTransformCache(X)
        head_mode = str(self.head).lower()

        if head_mode == "preval":
            probas_list = []
            for member_trf, clf_head in self.estimators_:
                Xt = member_trf.transform(
                    cache, n_jobs=self._numba_jobs, torch_jobs=self._torch_jobs
                )
                probas_list.append(clf_head.predict_proba(Xt))
                del Xt
            return _combine_weighted_probas(
                probas_list,
                self.weights_,
                self.n_classes_,
                class_prior=self.class_prior_,
                prior_correction=self.prior_correction,
            )

        votes = np.zeros((X.shape[0], self.n_classes_), dtype=np.float64)
        rows = np.arange(X.shape[0])
        for (member_trf, clf_head), w in zip(self.estimators_, self.weights_):
            Xt = member_trf.transform(
                cache, n_jobs=self._numba_jobs, torch_jobs=self._torch_jobs
            )
            preds = clf_head.predict(Xt)
            del Xt
            pred_idx = np.array(
                [self._class_dictionary[p] for p in preds], dtype=np.intp
            )
            votes[rows, pred_idx] += w

        if self._weight_sum <= 0:
            votes[:] = 1.0 / self.n_classes_
        else:
            votes /= self._weight_sum
        return _apply_prior_correction(votes, self.class_prior_, self.prior_correction)

    def _predict(self, X) -> np.ndarray:
        return _probas_to_labels(
            self._predict_proba(X), self.classes_, self.random_state
        )

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        if parameter_set == "results_comparison":
            return {"n_features_per_member": 200, "n_estimators": 5}
        if parameter_set == "contracting":
            return {
                "time_limit_in_minutes": 5,
                "n_features_per_member": 120,
                "contract_max_n_estimators": 2,
            }
        return {"n_features_per_member": 120, "n_estimators": 2}
