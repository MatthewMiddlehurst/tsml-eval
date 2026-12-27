"""Multi-view Specialist Arsenal classifier with Level-2 LOO stacking."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["SpecialistArsenalClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import Rocket
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _apply_prior_correction,
    _apply_series_scaler,
    _centre_logits,
    _channel_scale_anchors,
    _classifier_member_weight,
    _clean_3d_series,
    _combine_weighted_probas,
    _compute_channel_relevance_clf,
    _ConfigurableConvBlock,
    _extract_view,
    _fit_level2_classifier_stacker,
    _fit_series_scaler,
    _PrevalidatedRidgeClassifier,
    _probas_to_labels,
    _ProgressLogger,
    _resolve_numba_jobs,
    _transform_rocket_fast,
)
from tsml_eval.estimators.classification.convolution_based._rds_arsenal import (
    _RDSMemberTransform,
)

_CORE_SPECIALISTS_UV = (
    "amplitude_continuous_rocket",
    "raw_diff_mr9_unnorm",
    "raw_diff_mr9_znorm",
    "hilbert_kg6",
    "spectral_fft_hybrid",
    "competing_kg6_raw_diff",
    "coarse_fpe_raw_diff",
    "fine_fpe_raw_diff",
)
_CORE_SPECIALISTS_MV = (
    *_CORE_SPECIALISTS_UV,
    "mv_relevance_raw_diff",
    "mv_cross_channel_diff",
)


class _SpecialistMemberTransform:
    """Deterministic multi-view convolutional specialist transform + feature scaler."""

    def __init__(self, spec_name, n_features_budget=4000, is_regression=False):
        self.spec_name = spec_name
        self.n_features_budget = n_features_budget
        self.is_regression = is_regression

    def fit_transform(self, X_raw, rng, n_jobs, channel_relevance=None):
        """Fit specialist blocks on 3D ``X_raw`` and return standardised ``Xt``."""
        B = max(64, int(self.n_features_budget))
        half_B = max(32, B // 2)
        name = self.spec_name
        self.steps_ = []
        parts = []

        if name == "amplitude_continuous_rocket":
            n_k = max(1, half_B // 4) if self.is_regression else max(1, half_B // 2)
            for mode in ("none", "instance_znorm"):
                s_state = _fit_series_scaler(X_raw, mode)
                Xs = _extract_view(_apply_series_scaler(X_raw, s_state), "raw", 11)
                seed = int(rng.randint(np.iinfo(np.int32).max))
                rk = Rocket(
                    n_kernels=n_k,
                    normalise=False,
                    n_jobs=n_jobs,
                    random_state=seed,
                )._fit(Xs)
                parts.append(
                    _transform_rocket_fast(
                        rk, Xs, n_jobs=n_jobs, four_features=self.is_regression
                    )
                )
                self.steps_.append(("rocket", s_state, "raw", rk))
            self.add_anchors_ = False

        elif name == "raw_diff_mr9_unnorm":
            self.series_scaler_ = _fit_series_scaler(X_raw, "none")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="mr9",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "mpv", "lspv", "zcr"),
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = False

        elif name == "raw_diff_mr9_znorm":
            self.series_scaler_ = _fit_series_scaler(X_raw, "instance_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="mr9",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "mpv", "lspv", "zcr"),
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        elif name == "hilbert_kg6":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            sub_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            blk = _ConfigurableConvBlock(
                engine="kg6",
                view_name="hilbert",
                n_features_budget=B,
                pool_ops=("ppv", "mpv", "lspv", "zcr"),
                include_competing=False,
            )
            parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
            self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        elif name == "spectral_fft_hybrid":
            self.series_scaler_ = _fit_series_scaler(X_raw, "none")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            sub_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            blk = _ConfigurableConvBlock(
                engine="kg6",
                view_name="fft",
                n_features_budget=half_B,
                pool_ops=("ppv", "zcr"),
                include_competing=False,
                beta=2.0,
            )
            parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
            self.steps_.append(("block", blk))

            X_fft = _extract_view(Xs, "fft", min_length=11)
            n_k = max(1, half_B // 4) if self.is_regression else max(1, half_B // 2)
            seed = int(rng.randint(np.iinfo(np.int32).max))
            rk = Rocket(
                n_kernels=n_k,
                normalise=False,
                n_jobs=n_jobs,
                random_state=seed,
            )._fit(X_fft)
            parts.append(
                _transform_rocket_fast(
                    rk, X_fft, n_jobs=n_jobs, four_features=self.is_regression
                )
            )
            self.steps_.append(("rocket_scaled", "fft", rk))
            self.add_anchors_ = False

        elif name == "competing_kg6_raw_diff":
            self.series_scaler_ = _fit_series_scaler(X_raw, "none")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="kg6",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "zcr"),
                    include_competing=True,
                    beta=0.0,
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = False

        elif name == "coarse_fpe_raw_diff":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="kg6",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "mpv"),
                    include_competing=True,
                    beta=1.5,
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        elif name == "fine_fpe_raw_diff":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="kg6",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "zcr"),
                    include_competing=True,
                    beta=5.0,
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        elif name == "mv_relevance_raw_diff":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="mr9",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "mpv", "lspv", "zcr"),
                    relevance=channel_relevance,
                    diff_pair_prob=0.0,
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        elif name == "mv_cross_channel_diff":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            for view in ("raw", "diff1"):
                sub_seed = int(rng.randint(np.iinfo(np.int32).max))
                sub_rng = np.random.RandomState(sub_seed)
                blk = _ConfigurableConvBlock(
                    engine="kg6",
                    view_name=view,
                    n_features_budget=half_B,
                    pool_ops=("ppv", "zcr", "mpv"),
                    include_competing=True,
                    relevance=channel_relevance,
                    diff_pair_prob=1.0,
                )
                parts.append(blk.fit_transform(Xs, sub_rng, n_jobs=n_jobs))
                self.steps_.append(("block", blk))
            self.add_anchors_ = self.is_regression

        else:
            raise ValueError(f"Unknown specialist: {name!r}")

        if self.add_anchors_:
            parts.append(_channel_scale_anchors(X_raw))

        Xt = np.hstack(parts)
        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        self.scaler_ = StandardScaler(with_mean=True)
        return self.scaler_.fit_transform(Xt).astype(np.float32, copy=False)

    def transform(self, X_raw, n_jobs):
        """Transform test 3D ``X_raw`` using the fitted specialist."""
        parts = []
        Xs = (
            _apply_series_scaler(X_raw, self.series_scaler_)
            if hasattr(self, "series_scaler_")
            else None
        )

        for step in self.steps_:
            kind = step[0]
            if kind == "rocket":
                _, s_state, view, rk = step
                Xv = _extract_view(_apply_series_scaler(X_raw, s_state), view, 11)
                parts.append(
                    _transform_rocket_fast(
                        rk, Xv, n_jobs=n_jobs, four_features=self.is_regression
                    )
                )
            elif kind == "rocket_scaled":
                _, view, rk = step
                Xv = _extract_view(Xs, view, min_length=11)
                parts.append(
                    _transform_rocket_fast(
                        rk, Xv, n_jobs=n_jobs, four_features=self.is_regression
                    )
                )
            elif kind == "block":
                _, blk = step
                parts.append(blk.transform(Xs, n_jobs=n_jobs))

        if self.add_anchors_:
            parts.append(_channel_scale_anchors(X_raw))

        Xt = np.hstack(parts)
        Xt = np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        return self.scaler_.transform(Xt).astype(np.float32, copy=False)


class SpecialistArsenalClassifier(BaseClassifier):
    """Multi-view Specialist Arsenal classifier with Level-2 LOO stacking.

    Constructs a deterministic panel of 8 orthogonal multi-view convolutional
    specialists (10 on multivariate inputs) covering amplitude, shape+derivative
    multi-pooling, discrete Hilbert quadrature, spectral log-periodogram
    convolutions, competing binary kernel dictionaries, coarse/fine sinusoidal
    FPE temporal bindings, and multivariate channel/cross-channel specialists,
    optionally extended with a randomised ``RDSArsenal`` tail and combined via a
    leak-free Level-2 ``_PrevalidatedRidgeClassifier`` stacker on out-of-fold LOO
    logits.

    Parameters
    ----------
    n_estimators : int, default=0
        Total ensemble size when ``time_limit_in_minutes <= 0``. ``0`` builds only
        the deterministic core panel (8 univariate / 10 multivariate); values
        larger than the core panel append randomised ``RDSArsenal`` members up to
        ``n_estimators``.
    n_features_per_member : int, default=4000
        Target feature budget per specialist / tail member.
    combiner : {"stack", "weighted"}, default="stack"
        Meta-combination mode: ``"stack"`` fits a Level-2
        ``_PrevalidatedRidgeClassifier`` on centred LOO logits (falling back to
        ``"weighted"`` when ``n_cases < 10`` or ``n_classes_ == 1``);
        ``"weighted"`` uses LOO-skill weighted probability averaging.
    weight_power : float, default=4.0
        Exponent applied to member LOO skill/accuracy weights.
    weight_metric : {"nll_skill", "loocv_acc"}, default="nll_skill"
        Member weighting metric when ``combiner="weighted"`` or fallback applies.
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
        n_estimators=0,
        n_features_per_member=4000,
        combiner="stack",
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
        self.combiner = combiner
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
        comb_mode = str(self.combiner).lower()
        if comb_mode not in ("stack", "weighted"):
            raise ValueError(
                f"Unknown combiner={self.combiner!r}. Choose 'stack' or 'weighted'."
            )
        if self.prior_correction < 0:
            raise ValueError(
                f"prior_correction must be non-negative, got {self.prior_correction}."
            )
        time_limit = float(self.time_limit_in_minutes) * 60.0
        if time_limit <= 0 and self.n_estimators < 0:
            raise ValueError(f"n_estimators must be >= 0, got {self.n_estimators}.")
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

        core_names = (
            _CORE_SPECIALISTS_MV if self.n_channels_ > 1 else _CORE_SPECIALISTS_UV
        )
        if time_limit > 0:
            max_members = self.contract_max_n_estimators
        elif self.n_estimators == 0:
            max_members = len(core_names)
        else:
            max_members = self.n_estimators

        rng = check_random_state(self.random_state)
        logger = _ProgressLogger(
            cls_name=type(self).__name__,
            verbose=self.verbose,
            n_cases=self.n_cases_,
            n_channels=self.n_channels_,
            n_timepoints=self.n_timepoints_,
            n_jobs=self._numba_jobs,
            target_n=max_members,
            time_limit_seconds=time_limit,
            contract_max_n=self.contract_max_n_estimators,
            extra=f"combiner={comb_mode}",
        )
        logger.start()

        self.estimators_ = []
        self.weights_ = []
        self.specialist_names_ = []
        heads = []

        while len(self.estimators_) < max_members:
            if (
                time_limit > 0
                and len(self.estimators_) > 0
                and logger.elapsed() >= time_limit
            ):
                break

            idx = len(self.estimators_)
            member_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            if idx < len(core_names):
                spec_name = core_names[idx]
                member_trf = _SpecialistMemberTransform(
                    spec_name=spec_name,
                    n_features_budget=self.n_features_per_member,
                    is_regression=False,
                )
            else:
                spec_name = f"rds_tail_{idx - len(core_names)}"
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
            del Xt

            self.estimators_.append((member_trf, clf_head))
            self.weights_.append(w)
            self.specialist_names_.append(spec_name)
            heads.append(clf_head)
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        if comb_mode == "stack":
            self.meta_scaler_, self.meta_estimator_ = _fit_level2_classifier_stacker(
                heads, y, self.n_classes_
            )
        else:
            self.meta_scaler_, self.meta_estimator_ = None, None

        logger.finish(self.n_estimators_)

        if not return_train_probas:
            return None
        if self.n_classes_ == 1:
            return np.ones((self.n_cases_, 1), dtype=np.float64)
        if self.meta_estimator_ is not None:
            return _apply_prior_correction(
                self.meta_estimator_.loocv_proba_,
                self.class_prior_,
                self.prior_correction,
            )
        return _combine_weighted_probas(
            [h.loocv_proba_ for h in heads],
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
        if self.meta_estimator_ is not None:
            logit_blocks = []
            for member_trf, clf_head in self.estimators_:
                Xt = member_trf.transform(X_raw, n_jobs=self._numba_jobs)
                logit_blocks.append(_centre_logits(clf_head.decision_logits(Xt)))
                del Xt
            meta_X = self.meta_scaler_.transform(np.hstack(logit_blocks)).astype(
                np.float32, copy=False
            )
            raw_probas = self.meta_estimator_.predict_proba(meta_X)
            return _apply_prior_correction(
                raw_probas, self.class_prior_, self.prior_correction
            )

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
            return {"n_features_per_member": 350, "n_estimators": 4}
        if parameter_set == "contracting":
            return {
                "time_limit_in_minutes": 5,
                "n_features_per_member": 250,
                "contract_max_n_estimators": 2,
            }
        return {"n_features_per_member": 250, "n_estimators": 3}
