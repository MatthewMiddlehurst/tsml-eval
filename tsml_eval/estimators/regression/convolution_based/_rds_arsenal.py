"""Randomised Design-Space Arsenal (RDS-Arsenal) regressor."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["RDSArsenalRegressor"]

import numpy as np
from aeon.regression import BaseRegressor
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _clean_3d_series,
    _combine_weighted_predictions,
    _compute_channel_relevance_reg,
    _PrevalidatedRidgeRegressor,
    _ProgressLogger,
    _regressor_member_weight,
    _resolve_numba_jobs,
)
from tsml_eval.estimators.classification.convolution_based._rds_arsenal import (
    _RDSMemberTransform,
)


class RDSArsenalRegressor(BaseRegressor):
    """Randomised Design-Space Arsenal (RDS-Arsenal) convolutional regressor.

    Pure-Numba/SciPy extrinsic regressor sampling fine-grained convolutional
    design recipes across representation views, amplitude-preserving scaling
    modes, kernel families, pooling subsets, FPE temporal bindings, and
    correlation-guided multivariate channel subsets, fitted with
    ``_PrevalidatedRidgeRegressor`` heads.

    Parameters
    ----------
    n_estimators : int, default=25
        Number of ensemble members when ``time_limit_in_minutes <= 0``.
    n_features_per_member : int, default=3500
        Target feature budget per ensemble member.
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
        n_estimators=25,
        n_features_per_member=3500,
        weight_power=4.0,
        time_limit_in_minutes=0.0,
        contract_max_n_estimators=100,
        n_jobs=1,
        random_state=None,
        verbose=0,
    ):
        self.n_estimators = n_estimators
        self.n_features_per_member = n_features_per_member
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

        X_raw = _clean_3d_series(X, min_length=1)
        self.channel_relevance_ = _compute_channel_relevance_reg(X_raw, y)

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
        loocv_preds = []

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
            if return_train_preds:
                loocv_preds.append(reg_head.loocv_predictions_.copy())
            del Xt

            self.estimators_.append((member_trf, reg_head))
            self.weights_.append(w)
            self.member_recipes_.append(member_trf.recipe_summary())
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        logger.finish(self.n_estimators_)

        if not return_train_preds:
            return None
        return _combine_weighted_predictions(loocv_preds, self.weights_)

    def _predict(self, X) -> np.ndarray:
        X_raw = _clean_3d_series(X, min_length=1)
        preds = []
        for member_trf, reg_head in self.estimators_:
            Xt = member_trf.transform(X_raw, n_jobs=self._numba_jobs)
            preds.append(reg_head.predict(Xt))
            del Xt
        return _combine_weighted_predictions(preds, self.weights_)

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
