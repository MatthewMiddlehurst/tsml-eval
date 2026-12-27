"""Multi-view Specialist Arsenal regressor with Level-2 LOO stacking."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["SpecialistArsenalRegressor"]

import numpy as np
from aeon.regression import BaseRegressor
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _clean_3d_series,
    _combine_weighted_predictions,
    _compute_channel_relevance_reg,
    _fit_level2_regressor_stacker,
    _PrevalidatedRidgeRegressor,
    _ProgressLogger,
    _regressor_member_weight,
    _resolve_numba_jobs,
)
from tsml_eval.estimators.classification.convolution_based._rds_arsenal import (
    _RDSMemberTransform,
)
from tsml_eval.estimators.classification.convolution_based._specialist_arsenal import (
    _CORE_SPECIALISTS_MV,
    _CORE_SPECIALISTS_UV,
    _SpecialistMemberTransform,
)


class SpecialistArsenalRegressor(BaseRegressor):
    """Multi-view Specialist Arsenal regressor with Level-2 LOO stacking.

    Constructs a deterministic panel of 8 orthogonal multi-view convolutional
    specialists (10 on multivariate inputs), optionally extended with a
    randomised ``RDSArsenal`` tail, and combines their out-of-fold LOO
    predictions via a Level-2 ``_PrevalidatedRidgeRegressor`` stacker.

    Parameters
    ----------
    n_estimators : int, default=0
        Total ensemble size when ``time_limit_in_minutes <= 0``. ``0`` builds only
        the deterministic core panel (8 univariate / 10 multivariate); values
        larger than the core panel append randomised ``RDSArsenal`` members.
    n_features_per_member : int, default=4000
        Target feature budget per specialist / tail member.
    combiner : {"stack", "weighted"}, default="stack"
        Meta-combination mode: ``"stack"`` fits a Level-2
        ``_PrevalidatedRidgeRegressor`` on member LOO predictions (falling back
        to ``"weighted"`` when ``n_cases < 10`` or constant ``y``);
        ``"weighted"`` uses LOO MSE-skill weighted averaging.
    weight_power : float, default=4.0
        Exponent applied to member LOO MSE-skill weights.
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
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_n_estimators = contract_max_n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

        super().__init__()

    def _fit(self, X, y):
        self._fit_ensemble(X, y, return_train_preds=False)
        return self

    def _fit_predict(self, X, y) -> np.ndarray:
        return self._fit_ensemble(X, y, return_train_preds=True)

    def _fit_ensemble(self, X, y, return_train_preds=False):
        comb_mode = str(self.combiner).lower()
        if comb_mode not in ("stack", "weighted"):
            raise ValueError(
                f"Unknown combiner={self.combiner!r}. Choose 'stack' or 'weighted'."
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

        X_raw = _clean_3d_series(X, min_length=1)
        self.channel_relevance_ = _compute_channel_relevance_reg(X_raw, y)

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
                    is_regression=True,
                )
            else:
                spec_name = f"rds_tail_{idx - len(core_names)}"
                member_trf = _RDSMemberTransform(
                    n_features_budget=self.n_features_per_member,
                    is_regression=True,
                )

            Xt = member_trf.fit_transform(
                X_raw,
                member_rng,
                n_jobs=self._numba_jobs,
                channel_relevance=self.channel_relevance_,
            )
            reg_head = _PrevalidatedRidgeRegressor().fit(Xt, y)
            w = _regressor_member_weight(
                reg_head, weight_power=float(self.weight_power)
            )
            del Xt

            self.estimators_.append((member_trf, reg_head))
            self.weights_.append(w)
            self.specialist_names_.append(spec_name)
            heads.append(reg_head)
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        if comb_mode == "stack":
            self.meta_scaler_, self.meta_estimator_ = _fit_level2_regressor_stacker(
                heads, y
            )
        else:
            self.meta_scaler_, self.meta_estimator_ = None, None

        logger.finish(self.n_estimators_)

        if not return_train_preds:
            return None
        if self.meta_estimator_ is not None:
            return self.meta_estimator_.loocv_predictions_.copy()
        return _combine_weighted_predictions(
            [h.loocv_predictions_ for h in heads], self.weights_
        )

    def _predict(self, X) -> np.ndarray:
        X_raw = _clean_3d_series(X, min_length=1)
        preds = []
        for member_trf, reg_head in self.estimators_:
            Xt = member_trf.transform(X_raw, n_jobs=self._numba_jobs)
            preds.append(reg_head.predict(Xt))
            del Xt
        if self.meta_estimator_ is not None:
            meta_X = self.meta_scaler_.transform(
                np.column_stack([p.astype(np.float32) for p in preds])
            ).astype(np.float32, copy=False)
            return self.meta_estimator_.predict(meta_X)
        return _combine_weighted_predictions(preds, self.weights_)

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
