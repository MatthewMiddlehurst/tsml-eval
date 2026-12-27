"""Modernised Arsenal convolutional ensemble regressor."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["ArsenalEnsembleRegressor"]

import numpy as np
from aeon.regression import BaseRegressor
from aeon.utils.validation import check_n_jobs
from aeon.utils.validation._dependencies import _check_soft_dependencies
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_ensemble import (
    _ArsenalMemberTransform,
    _ArsenalTransformCache,
    _resolve_transform_pool,
)
from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    _combine_weighted_predictions,
    _PrevalidatedRidgeRegressor,
    _ProgressLogger,
    _regressor_member_weight,
    _resolve_numba_jobs,
)


class ArsenalEnsembleRegressor(BaseRegressor):
    """Modernised Arsenal convolutional ensemble regressor.

    Pairs matched-budget convolutional transforms (``"rocket"``, ``"minirocket"``,
    ``"multirocket"``, ``"hydra"``, or heterogeneous pools ``"rmm"``, ``"rmmh"``)
    with ``_PrevalidatedRidgeRegressor`` heads weighted by exact leave-one-out
    MSE skill.

    Parameters
    ----------
    n_estimators : int, default=25
        Number of ensemble members when ``time_limit_in_minutes <= 0``.
    n_features_per_member : int, default=4000
        Target feature budget per ensemble member.
    transforms : str or Sequence[str], default="rocket"
        Single transform name, preset pool (``"rmm"``, ``"rmmh"``, ``"full"``), or
        sequence of transform names sampled uniformly per member.
    weight_power : float, default=4.0
        Exponent applied to member LOO MSE-skill weights.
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
        weight_power=4.0,
        time_limit_in_minutes=0.0,
        contract_max_n_estimators=100,
        n_jobs=1,
        random_state=None,
        verbose=0,
    ):
        self.n_estimators = n_estimators
        self.n_features_per_member = n_features_per_member
        self.transforms = transforms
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
        pool = _resolve_transform_pool(self.transforms)
        if "hydra" in pool:
            _check_soft_dependencies("torch", severity="error")

        time_limit = float(self.time_limit_in_minutes) * 60.0
        if time_limit <= 0 and self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators}.")
        if time_limit > 0 and self.contract_max_n_estimators < 1:
            raise ValueError(
                "contract_max_n_estimators must be >= 1, "
                f"got {self.contract_max_n_estimators}."
            )

        self.n_cases_, self.n_channels_, self.n_timepoints_ = X.shape
        self._torch_jobs = check_n_jobs(self.n_jobs)
        self._numba_jobs = _resolve_numba_jobs(self.n_jobs)

        rng = check_random_state(self.random_state)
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
            extra=f"transforms={self.transforms}",
        )
        logger.start()

        self.estimators_ = []
        self.weights_ = []
        self.member_transforms_ = []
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

            t_name = pool[int(rng.randint(len(pool)))] if len(pool) > 1 else pool[0]
            member_trf = _ArsenalMemberTransform(
                transform_name=t_name,
                n_features_budget=self.n_features_per_member,
                with_mean=True,
                is_regression=True,
            )
            member_rng = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            Xt = member_trf.fit_transform(
                cache, member_rng, n_jobs=self._numba_jobs, torch_jobs=self._torch_jobs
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
            self.member_transforms_.append(t_name)
            logger.on_member(len(self.estimators_))

        self.n_estimators_ = len(self.estimators_)
        logger.finish(self.n_estimators_)

        if not return_train_preds:
            return None
        return _combine_weighted_predictions(loocv_preds, self.weights_)

    def _predict(self, X) -> np.ndarray:
        cache = _ArsenalTransformCache(X)
        preds = []
        for member_trf, reg_head in self.estimators_:
            Xt = member_trf.transform(
                cache, n_jobs=self._numba_jobs, torch_jobs=self._torch_jobs
            )
            preds.append(reg_head.predict(Xt))
            del Xt
        return _combine_weighted_predictions(preds, self.weights_)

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
