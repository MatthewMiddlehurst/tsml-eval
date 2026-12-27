"""Single-pass shared-convolution Multi-Head Arsenal regressor."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["MultiHeadArsenalRegressor"]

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
from tsml_eval.estimators.classification.convolution_based._multihead_arsenal import (
    _HEAD_FAMILIES,
    _VIEW_SPECS,
    _MultiHeadViewExtractor,
)


class MultiHeadArsenalRegressor(BaseRegressor):
    """Single-pass shared-convolution Multi-Head Arsenal regressor.

    Executes ``n_passes`` shared length-6 shift-add + competing-group sweeps
    across 4 representations (``Raw [unnorm]``, ``Raw [z-norm] + Diff1``,
    ``Hilbert``, ``FFT``) and fits independent ``_PrevalidatedRidgeRegressor``
    heads on the ``24`` decoupled scale/pooling/temporal views per pass.

    Parameters
    ----------
    n_passes : int, default=1
        Number of seeded 4-view passes when ``time_limit_in_minutes <= 0``
        (``24`` heads per pass).
    n_biases_per_view : int, default=1240
        Number of kernel-dilation bias thresholds per view sweep.
    combiner : {"weighted", "stack"}, default="weighted"
        Ensemble combination mode: LOO MSE-skill weighted average
        (``"weighted"``) or Level-2 ``_PrevalidatedRidgeRegressor`` stacker
        (``"stack"``).
    weight_power : float, default=4.0
        Exponent applied to head LOO MSE-skill weights.
    time_limit_in_minutes : float, default=0.0
        Optional time contract in minutes overriding ``n_passes`` when ``> 0``.
    contract_max_passes : int, default=4
        Maximum number of 24-head passes built under ``time_limit_in_minutes > 0``.
    n_jobs : int, default=1
        Number of threads used for Numba convolutional sweeps.
    random_state : int, RandomState instance or None, default=None
        Random seed or generator.
    verbose : int, default=0
        Verbosity level (``0`` silent, ``1`` periodic progress, ``2`` per view).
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
        n_passes=1,
        n_biases_per_view=1240,
        combiner="weighted",
        weight_power=4.0,
        time_limit_in_minutes=0.0,
        contract_max_passes=4,
        n_jobs=1,
        random_state=None,
        verbose=0,
    ):
        self.n_passes = n_passes
        self.n_biases_per_view = n_biases_per_view
        self.combiner = combiner
        self.weight_power = weight_power
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_passes = contract_max_passes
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
        if comb_mode not in ("weighted", "stack"):
            raise ValueError(
                f"Unknown combiner={self.combiner!r}. Choose 'weighted' or 'stack'."
            )
        time_limit = float(self.time_limit_in_minutes) * 60.0
        if time_limit <= 0 and self.n_passes < 1:
            raise ValueError(f"n_passes must be >= 1, got {self.n_passes}.")
        if time_limit > 0 and self.contract_max_passes < 1:
            raise ValueError(
                f"contract_max_passes must be >= 1, got {self.contract_max_passes}."
            )

        self.n_cases_, self.n_channels_, self.n_timepoints_ = X.shape
        self._numba_jobs = _resolve_numba_jobs(self.n_jobs)

        X_raw = _clean_3d_series(X, min_length=1)
        self.channel_relevance_ = _compute_channel_relevance_reg(X_raw, y)

        max_passes = self.contract_max_passes if time_limit > 0 else self.n_passes
        rng = check_random_state(self.random_state)
        logger = _ProgressLogger(
            cls_name=type(self).__name__,
            verbose=self.verbose,
            n_cases=self.n_cases_,
            n_channels=self.n_channels_,
            n_timepoints=self.n_timepoints_,
            n_jobs=self._numba_jobs,
            target_n=24 * max_passes,
            time_limit_seconds=time_limit,
            contract_max_n=24 * max_passes,
            extra=f"n_passes={max_passes}, combiner={comb_mode}",
        )
        logger.start()

        self.view_groups_ = []
        self.weights_ = []
        self.head_names_ = []
        all_heads = []
        passes_built = 0

        while passes_built < max_passes:
            if time_limit > 0 and passes_built > 0 and logger.elapsed() >= time_limit:
                break

            for view_spec in _VIEW_SPECS:
                view_rng = np.random.RandomState(
                    int(rng.randint(np.iinfo(np.int32).max))
                )
                extractor = _MultiHeadViewExtractor(
                    view_spec=view_spec,
                    n_biases_per_view=self.n_biases_per_view,
                    is_regression=True,
                    relevance=self.channel_relevance_,
                )
                head_mats = extractor.fit_transform(
                    X_raw, view_rng, n_jobs=self._numba_jobs
                )
                view_heads = []
                for fam_name, Xt_h in zip(_HEAD_FAMILIES, head_mats):
                    reg_h = _PrevalidatedRidgeRegressor().fit(Xt_h, y)
                    w = _regressor_member_weight(
                        reg_h, weight_power=float(self.weight_power)
                    )
                    view_heads.append(reg_h)
                    all_heads.append(reg_h)
                    self.weights_.append(w)
                    self.head_names_.append(f"p{passes_built}_{view_spec}_{fam_name}")
                del head_mats
                self.view_groups_.append((extractor, view_heads))
                logger.on_member(len(all_heads))

            passes_built += 1

        self.n_passes_ = passes_built
        self.n_estimators_ = len(all_heads)

        if comb_mode == "stack":
            self.meta_scaler_, self.meta_estimator_ = _fit_level2_regressor_stacker(
                all_heads, y
            )
        else:
            self.meta_scaler_, self.meta_estimator_ = None, None

        logger.finish(self.n_estimators_)

        if not return_train_preds:
            return None
        if self.meta_estimator_ is not None:
            return self.meta_estimator_.loocv_predictions_.copy()
        return _combine_weighted_predictions(
            [h.loocv_predictions_ for h in all_heads], self.weights_
        )

    def _predict(self, X) -> np.ndarray:
        X_raw = _clean_3d_series(X, min_length=1)
        preds = []
        for extractor, view_heads in self.view_groups_:
            head_mats = extractor.transform(X_raw, n_jobs=self._numba_jobs)
            for reg_h, Xt_h in zip(view_heads, head_mats):
                preds.append(reg_h.predict(Xt_h))
            del head_mats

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
            return {"n_biases_per_view": 248, "n_passes": 1}
        if parameter_set == "contracting":
            return {
                "time_limit_in_minutes": 5,
                "n_biases_per_view": 124,
                "contract_max_passes": 1,
            }
        return {"n_biases_per_view": 124, "n_passes": 1}
