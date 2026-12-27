"""Randomised Design-Space Arsenal (RDS-Arsenal) classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["RDSArsenalClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import Rocket
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _apply_series_scaler,
    _channel_scale_anchors,
    _classifier_member_weight,
    _clean_3d_series,
    _combine_weighted_probas,
    _compute_channel_relevance_clf,
    _ConfigurableConvBlock,
    _extract_view,
    _fit_series_scaler,
    _PrevalidatedRidgeClassifier,
    _probas_to_labels,
    _ProgressLogger,
    _resolve_numba_jobs,
    _transform_rocket_fast,
)

_CANDIDATE_VIEWS = ("raw", "diff1", "hilbert", "fft")
_FPE_BETAS = (0.5, 1.5, 3.5, 7.0)
_KG6_POOLS = ("ppv", "zcr", "mpv", "lspv", "mipv")
_MR9_POOLS = ("ppv", "zcr", "mpv", "lspv")


def _sample_pool_subset(candidates, n_pick, rng, require_ppv=False):
    """Draw ``n_pick`` distinct pooling operator names from ``candidates``."""
    if require_ppv:
        others = [op for op in candidates if op != "ppv"]
        chosen = rng.choice(others, size=max(0, n_pick - 1), replace=False).tolist()
        return ("ppv", *chosen)
    chosen = rng.choice(candidates, size=n_pick, replace=False).tolist()
    return tuple(chosen)


class _RDSMemberTransform:
    """Single Randomised Design-Space convolutional member recipe."""

    def __init__(self, n_features_budget=3500, is_regression=False):
        self.n_features_budget = n_features_budget
        self.is_regression = is_regression

    def fit_transform(self, X_raw, rng, n_jobs, channel_relevance=None):
        """Sample a convolutional recipe, fit on ``X_raw``, and return scaled ``Xt``."""
        B = max(32, int(self.n_features_budget))
        n_channels = X_raw.shape[1]

        # 1. Input representation view (1 view 40%, 2-view pair 60%)
        n_views = 1 if rng.rand() < 0.40 else 2
        view_idx = rng.choice(len(_CANDIDATE_VIEWS), size=n_views, replace=False)
        self.views_ = tuple(_CANDIDATE_VIEWS[int(i)] for i in view_idx)

        # 2. Series scaling mode
        if self.is_regression:
            modes = ("none", "dataset_channel_znorm", "instance_znorm")
            probs = (0.50, 0.35, 0.15)
        else:
            modes = ("none", "instance_znorm", "dataset_channel_znorm")
            probs = (0.35, 0.35, 0.30)
        self.scale_mode_ = modes[int(rng.choice(3, p=probs))]
        self.series_scaler_ = _fit_series_scaler(X_raw, self.scale_mode_)
        X_scaled = _apply_series_scaler(X_raw, self.series_scaler_)

        # 3. Kernel engine
        u_eng = rng.rand()
        if u_eng < 0.45:
            self.engine_ = "kg6"
        elif u_eng < 0.80:
            self.engine_ = "mr9"
        else:
            self.engine_ = "rocket"

        # 4. Per-member FPE temporal binding
        if self.engine_ != "rocket" and rng.rand() < 0.50:
            self.beta_ = float(_FPE_BETAS[int(rng.randint(len(_FPE_BETAS)))])
        else:
            self.beta_ = 0.0

        # 5. Pooling operators & competing counts
        n_ops = 2 if rng.rand() < 0.50 else 3
        if self.engine_ == "kg6":
            self.pool_ops_ = _sample_pool_subset(
                _KG6_POOLS, n_ops, rng, require_ppv=(self.beta_ > 0.0)
            )
            self.include_competing_ = bool(rng.rand() < 0.70)
        elif self.engine_ == "mr9":
            self.pool_ops_ = _sample_pool_subset(
                _MR9_POOLS, n_ops, rng, require_ppv=(self.beta_ > 0.0)
            )
            self.include_competing_ = False
        else:
            self.pool_ops_ = (
                ("ppv", "max", "mean", "min") if self.is_regression else ("ppv", "max")
            )
            self.include_competing_ = False

        # 6. Multivariate channel relevance & signed difference pairs
        use_rel = (
            n_channels > 1 and channel_relevance is not None and bool(rng.rand() < 0.50)
        )
        rel_vec = channel_relevance if use_rel else None
        diff_prob = 0.20 if n_channels > 1 else 0.0

        view_budget = max(32, B // len(self.views_))
        self.blocks_ = []
        parts = []

        for v_name in self.views_:
            if self.engine_ == "rocket":
                Xv = _extract_view(X_scaled, v_name, min_length=11)
                Xv_proj, rocket_proj = self._fit_rocket_channel_view(
                    Xv, rng, rel_vec, diff_prob
                )
                n_k = (
                    max(1, view_budget // 4)
                    if self.is_regression
                    else max(1, view_budget // 2)
                )
                seed = int(rng.randint(np.iinfo(np.int32).max))
                rk = Rocket(
                    n_kernels=n_k,
                    normalise=False,
                    n_jobs=n_jobs,
                    random_state=seed,
                )._fit(Xv_proj)
                feat = _transform_rocket_fast(
                    rk, Xv_proj, n_jobs=n_jobs, four_features=self.is_regression
                )
                self.blocks_.append((v_name, rk, rocket_proj))
                parts.append(feat)
            else:
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine=self.engine_,
                    view_name=v_name,
                    n_features_budget=view_budget,
                    pool_ops=self.pool_ops_,
                    include_competing=self.include_competing_,
                    beta=self.beta_,
                    relevance=rel_vec,
                    diff_pair_prob=diff_prob,
                )
                parts.append(blk.fit_transform(X_scaled, sub_rng, n_jobs=n_jobs))
                self.blocks_.append(blk)

        if self.is_regression and self.scale_mode_ != "none":
            parts.append(_channel_scale_anchors(X_raw))

        Xt = np.hstack(parts)
        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        self.scaler_ = StandardScaler(with_mean=True)
        return self.scaler_.fit_transform(Xt).astype(np.float32, copy=False)

    def transform(self, X_raw, n_jobs):
        """Transform test 3D ``X_raw`` using the fitted member recipe."""
        X_scaled = _apply_series_scaler(X_raw, self.series_scaler_)
        parts = []
        for item in self.blocks_:
            if self.engine_ == "rocket":
                v_name, rk, rocket_proj = item
                Xv = _extract_view(X_scaled, v_name, min_length=11)
                Xv_proj = self._apply_rocket_channel_view(Xv, rocket_proj)
                parts.append(
                    _transform_rocket_fast(
                        rk, Xv_proj, n_jobs=n_jobs, four_features=self.is_regression
                    )
                )
            else:
                parts.append(item.transform(X_scaled, n_jobs=n_jobs))

        if self.is_regression and self.scale_mode_ != "none":
            parts.append(_channel_scale_anchors(X_raw))

        Xt = np.hstack(parts)
        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        return self.scaler_.transform(Xt).astype(np.float32, copy=False)

    @staticmethod
    def _fit_rocket_channel_view(Xv, rng, rel_vec, diff_prob):
        n_channels = Xv.shape[1]
        if n_channels <= 1 or (rel_vec is None and diff_prob <= 0.0):
            return Xv, None

        n_keep = max(2, min(n_channels, int(np.ceil(0.6 * n_channels))))
        kept = (
            rng.choice(n_channels, size=n_keep, replace=False, p=rel_vec)
            if rel_vec is not None
            else np.arange(n_channels, dtype=int)
        )
        n_pairs = max(1, min(8, len(kept) // 2)) if rng.rand() < diff_prob else 0
        pairs = []
        for _ in range(n_pairs):
            ab = rng.choice(n_channels, size=2, replace=False, p=rel_vec)
            pairs.append((int(ab[0]), int(ab[1])))
        proj = (np.asarray(kept, dtype=int), pairs)
        return _RDSMemberTransform._apply_rocket_channel_view(Xv, proj), proj

    @staticmethod
    def _apply_rocket_channel_view(Xv, proj):
        if proj is None:
            return Xv
        kept, pairs = proj
        base = Xv[:, kept, :]
        if not pairs:
            return base
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        diffs = np.stack(
            [(Xv[:, a, :] - Xv[:, b, :]) * inv_sqrt2 for a, b in pairs], axis=1
        )
        return np.concatenate((base, diffs), axis=1)

    def recipe_summary(self):
        """Return compact dict describing this member's sampled design recipe."""
        return {
            "views": self.views_,
            "scale_mode": self.scale_mode_,
            "engine": self.engine_,
            "pool_ops": self.pool_ops_,
            "competing": self.include_competing_,
            "beta": self.beta_,
        }


class RDSArsenalClassifier(BaseClassifier):
    """Randomised Design-Space Arsenal (RDS-Arsenal) convolutional classifier.

    Pure-Numba/SciPy ensemble in which each member samples a fine-grained
    convolutional design recipe across representation views (``raw``, ``diff1``,
    ``hilbert``, ``fft``), series normalisation modes, shift-add/continuous
    kernel families (``kg6``, ``mr9``, ``rocket``), pooling subsets, sinusoidal
    FPE temporal binding bandwidths, and prototype-guided multivariate channel
    combinations, fitted with calibrated ``_PrevalidatedRidgeClassifier`` heads.

    Parameters
    ----------
    n_estimators : int, default=25
        Number of ensemble members when ``time_limit_in_minutes <= 0``.
    n_features_per_member : int, default=3500
        Target feature budget per ensemble member.
    weight_power : float, default=4.0
        Exponent applied to member LOO skill/accuracy weights.
    weight_metric : {"nll_skill", "loocv_acc"}, default="nll_skill"
        Member weighting metric.
    prior_correction : float, default=0.0
        Non-negative exponent ``beta`` dividing combined probabilities by
        ``class_prior_ ** prior_correction`` before renormalising.
    time_limit_in_minutes : float, default=0.0
        Optional time contract in minutes overriding ``n_estimators`` when ``> 0``.
    contract_max_n_estimators : int, default=100
        Maximum number of members built under ``time_limit_in_minutes > 0``.
    n_jobs : int, default=1
        Number of threads used for Numba convolutional transforms.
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
        n_features_per_member=3500,
        weight_power=4.0,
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
        return _probas_to_labels(
            self._fit_predict_proba(X, y), self.classes_, self.random_state
        )

    def _fit_ensemble(self, X, y, return_train_probas=False):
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

        self.n_cases_, self.n_channels_, self.n_timepoints_ = X.shape
        self._numba_jobs = _resolve_numba_jobs(self.n_jobs)

        _, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / counts.sum()
        y_ind = np.array([self._class_dictionary[label] for label in y], dtype=int)

        X_raw = _clean_3d_series(X, min_length=1)
        self.channel_relevance_ = _compute_channel_relevance_clf(
            X_raw, y_ind, self.n_classes_
        )

        rng = check_random_state(self.random_state)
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
            extra=f"n_features_per_member={self.n_features_per_member}",
        )
        logger.start()

        self.estimators_ = []
        self.weights_ = []
        self.member_recipes_ = []
        loocv_probas = []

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

            member_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            member_trf = _RDSMemberTransform(
                n_features_budget=self.n_features_per_member,
                is_regression=False,
            )
            Xt = member_trf.fit_transform(
                X_raw,
                member_rng,
                n_jobs=self._numba_jobs,
                channel_relevance=self.channel_relevance_,
            )
            clf_head = _PrevalidatedRidgeClassifier().fit(Xt, y)
            w = _classifier_member_weight(
                clf_head,
                y_ind,
                weight_metric=self.weight_metric,
                weight_power=float(self.weight_power),
            )
            if return_train_probas:
                loocv_probas.append(clf_head.loocv_proba_.copy())
            del Xt

            self.estimators_.append((member_trf, clf_head))
            self.weights_.append(w)
            self.member_recipes_.append(member_trf.recipe_summary())
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        logger.finish(self.n_estimators_)

        if not return_train_probas:
            return None
        if self.n_classes_ == 1:
            return np.ones((self.n_cases_, 1), dtype=np.float64)
        return _combine_weighted_probas(
            loocv_probas,
            self.weights_,
            self.n_classes_,
            class_prior=self.class_prior_,
            prior_correction=self.prior_correction,
        )

    def _predict_proba(self, X) -> np.ndarray:
        if self.prior_correction < 0:
            raise ValueError(
                f"prior_correction must be non-negative, got {self.prior_correction}."
            )
        if self.n_classes_ == 1:
            return np.ones((X.shape[0], 1), dtype=np.float64)

        X_raw = _clean_3d_series(X, min_length=1)
        probas_list = []
        for member_trf, clf_head in self.estimators_:
            Xt = member_trf.transform(X_raw, n_jobs=self._numba_jobs)
            probas_list.append(clf_head.predict_proba(Xt))
            del Xt
        return _combine_weighted_probas(
            probas_list,
            self.weights_,
            self.n_classes_,
            class_prior=self.class_prior_,
            prior_correction=self.prior_correction,
        )

    def _predict(self, X) -> np.ndarray:
        return _probas_to_labels(
            self._predict_proba(X), self.classes_, self.random_state
        )

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        if parameter_set == "results_comparison":
            return {"n_features_per_member": 350, "n_estimators": 5}
        if parameter_set == "contracting":
            return {
                "time_limit_in_minutes": 5,
                "n_features_per_member": 250,
                "contract_max_n_estimators": 2,
            }
        return {"n_features_per_member": 250, "n_estimators": 2}
