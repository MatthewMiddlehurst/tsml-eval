"""Shared utilities for the modernised Arsenal ensemble estimators."""

__maintainer__ = ["MatthewMiddlehurst"]

import threading
import time
from contextlib import contextmanager
from itertools import combinations

import numpy as np
from aeon.utils.validation import check_n_jobs
from numba import config, get_num_threads, njit, prange, set_num_threads
from scipy.optimize import minimize
from scipy.signal import hilbert as sp_hilbert
from scipy.sparse import issparse
from scipy.stats import median_abs_deviation
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    TransformerMixin,
    is_classifier,
)
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _quiet_ridge_warnings,
)

try:
    from sklearn.utils.validation import validate_data as _validate_data
except ImportError:  # pragma: no cover

    def _validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)


try:
    from aeon.utils._parallel import _NUMBA_PARALLEL_LOCK
except ImportError:  # pragma: no cover
    _NUMBA_PARALLEL_LOCK = threading.Lock()

EPS = np.finfo(np.float32).eps
LOG_EPS = np.log(EPS)
_RIDGE_ALPHAS = np.logspace(-3, 3, 10)

# Kernel indices for length-6 binary competing groups (62 kernels in 5 groups)
KG6_IND1 = np.arange(6, dtype=np.int32)
KG6_IND2 = np.array(list(combinations(range(6), 2)), dtype=np.int32)
KG6_IND3 = np.array(list(combinations(range(6), 3)), dtype=np.int32)
KG6_IND4 = np.array(list(combinations(range(6), 4)), dtype=np.int32)
KG6_IND5 = np.array(list(combinations(range(6), 5)), dtype=np.int32)

# Kernel indices for length-9 ternary MiniRocket/MultiRocket kernels (84 kernels)
MR9_INDICES = np.array(list(combinations(range(9), 3)), dtype=np.int32)

# Pooling operator integer codes
POOL_PPV = 0
POOL_MPV = 1
POOL_LSPV = 2
POOL_MIPV = 3
POOL_ZCR = 4
POOL_NAME_TO_CODE = {
    "ppv": POOL_PPV,
    "mpv": POOL_MPV,
    "lspv": POOL_LSPV,
    "mipv": POOL_MIPV,
    "zcr": POOL_ZCR,
}


def _resolve_numba_jobs(n_jobs):
    """Resolve ``n_jobs`` and cap at Numba's configured threadpool limit."""
    return min(check_n_jobs(n_jobs), config.NUMBA_NUM_THREADS)


@contextmanager
def _numba_threads(n_jobs):
    """Execute a block under ``_NUMBA_PARALLEL_LOCK`` with ``n_jobs`` threads."""
    with _NUMBA_PARALLEL_LOCK:
        prev = get_num_threads()
        set_num_threads(n_jobs)
        try:
            yield
        finally:
            set_num_threads(prev)


@contextmanager
def _torch_threads(n_jobs):
    """Save and restore PyTorch CPU thread count around ``HydraTransformer`` calls."""
    import torch

    prev = torch.get_num_threads()
    torch.set_num_threads(n_jobs)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _format_duration(seconds):
    """Format a duration in seconds for concise progress logging."""
    if seconds < 10:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        minutes, rem = divmod(seconds, 60)
        return f"{int(minutes)}m {rem:.0f}s"
    hours, rem = divmod(seconds, 3600)
    minutes = rem // 60
    return f"{int(hours)}h {int(minutes)}m"


def _log_message(message):
    """Print a progress message to stdout with immediate flush."""
    print(message, flush=True)  # noqa: T201


class _ProgressLogger:
    """Progress logger matching aeon ``Arsenal`` format for ``tsml_slurm.py``."""

    def __init__(
        self,
        cls_name,
        verbose,
        n_cases,
        n_channels,
        n_timepoints,
        n_jobs,
        target_n,
        time_limit_seconds=0.0,
        contract_max_n=100,
        extra="",
    ):
        self.cls_name = cls_name
        self.verbose = verbose
        self.n_cases = n_cases
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_jobs = n_jobs
        self.target_n = target_n
        self.time_limit = float(time_limit_seconds)
        self.contract_max_n = contract_max_n
        self.extra = extra
        self.start_time = time.perf_counter()
        self.est_start_time = self.start_time
        self.progress_interval = self.time_limit / 10.0 if self.time_limit > 0 else 0.0
        self.next_progress = self.progress_interval
        self.step = max(1, (max(1, target_n) + 9) // 10)

    def elapsed(self):
        """Return seconds elapsed since fit started."""
        return time.perf_counter() - self.start_time

    def start(self):
        """Log fit header when ``verbose > 0``."""
        if self.verbose <= 0:
            return
        if self.time_limit > 0:
            fit_limit = (
                f"time_limit={_format_duration(self.time_limit)}, "
                f"max_n_estimators={self.contract_max_n}"
            )
        else:
            fit_limit = f"n_estimators={self.target_n}"
        mid = f"{self.extra}, " if self.extra else ""
        _log_message(
            f"[{self.cls_name}] Starting fit: n_cases={self.n_cases}, "
            f"n_channels={self.n_channels}, n_timepoints={self.n_timepoints}, "
            f"{mid}{fit_limit}, n_jobs={self.n_jobs}"
        )
        self.est_start_time = time.perf_counter()

    def on_member(self, built):
        """Log per-estimator or periodic progress update."""
        if self.verbose <= 0:
            return
        now = time.perf_counter()
        total_elapsed = now - self.start_time
        if self.time_limit > 0:
            if self.verbose >= 2:
                rem = _format_duration(max(0.0, self.time_limit - total_elapsed))
                _log_message(
                    f"[{self.cls_name}] Estimator {built}: "
                    f"elapsed={total_elapsed:.2f}s, contract_remaining={rem}"
                )
            elif total_elapsed >= self.next_progress:
                _log_message(
                    f"[{self.cls_name}] Progress: built={built}, "
                    f"elapsed={total_elapsed:.2f}s"
                )
                self.next_progress = total_elapsed + self.progress_interval
        else:
            if self.verbose >= 2:
                if built <= 1:
                    est_str = "estimated_remaining=estimating"
                else:
                    est_elapsed = now - self.est_start_time
                    rem_s = (est_elapsed / built) * max(0, self.target_n - built)
                    est_str = f"estimated_remaining={_format_duration(rem_s)}"
                _log_message(
                    f"[{self.cls_name}] Estimator {built}/{self.target_n}: "
                    f"elapsed={total_elapsed:.2f}s, {est_str}"
                )
            elif built % self.step == 0 or built == self.target_n:
                _log_message(
                    f"[{self.cls_name}] Progress: built={built}/{self.target_n}, "
                    f"elapsed={total_elapsed:.2f}s"
                )

    def finish(self, built):
        """Log fit completion summary when ``verbose > 0``."""
        if self.verbose > 0:
            _log_message(
                f"[{self.cls_name}] Finished fit: built={built}, "
                f"elapsed={self.elapsed():.2f}s"
            )


def _softmax(X):
    """Apply a numerically-clipped softmax along the last axis."""
    exp_X = np.exp(np.clip(X, LOG_EPS, -LOG_EPS))
    return exp_X / np.sum(exp_X, axis=-1, keepdims=True)


def _log_loss(c, *args):
    """Compute prevalidated negative log-likelihood for BFGS temperature scaling."""
    Y_signed, Y_loocv, target_mean = args
    P = _softmax(c * Y_loocv + target_mean)
    return -np.log(np.clip((Y_signed * P).max(1), 1e-38, 1.0)).sum()


def _check_sklearn_X(estimator, X):
    """Validate tabular input shape before ``validate_data``."""
    if issparse(X):
        return X
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    else:
        try:
            X = np.asarray(X)
        except Exception as err:
            task = "classifier" if is_classifier(estimator) else "regressor"
            raise ValueError(
                f"{estimator.__class__.__name__} is not a time series {task}. "
                "A valid 2D sklearn input is required."
            ) from err

    if isinstance(X, np.ndarray) and X.ndim == 3 and X.shape[1] == 1:
        return X.reshape(X.shape[0], -1)
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        task = "classifier" if is_classifier(estimator) else "regressor"
        raise ValueError(
            f"{estimator.__class__.__name__} is not a time series {task}. "
            "A valid 2D sklearn input is required."
        )
    return X


def _validate_lambdas(lambdas):
    """Validate and convert ridge search grid ``lambdas`` to ``float32``."""
    if lambdas is None:
        arr = np.logspace(-3, 3, 10).astype(np.float32)
    else:
        arr = np.asarray(lambdas, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("lambdas must contain at least one positive value.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lambdas must contain only finite values.")
    if np.any(arr <= 0):
        raise ValueError("lambdas must contain only positive values.")
    return arr


class _PrevalidatedRidgeClassifier(ClassifierMixin, BaseEstimator):
    """Prevalidated ridge classifier with exact LOO probabilities (aeon#4208 port).

    Parameters
    ----------
    lambdas : array-like or None, default=None
        Positive ridge regularisation grid. Defaults to ``np.logspace(-3, 3, 10)``.
    """

    def __init__(self, lambdas=None):
        self.lambdas = lambdas

    def fit(self, X, y):
        """Fit prevalidated ridge classifier on 2D features ``X`` and labels ``y``."""
        X = _check_sklearn_X(self, X)
        X, y = _validate_data(
            self,
            X=X,
            y=y,
            ensure_min_samples=2,
            accept_sparse=False,
            dtype=np.float32,
        )
        check_classification_targets(y)

        if not np.isfinite(np.vdot(X, X)):
            raise ValueError(
                "X sum-of-squares overflowed float32; scale features before fitting."
            )

        self.lambdas_ = _validate_lambdas(self.lambdas)
        self.n_cases_, self.n_atts_ = X.shape

        self.label_binarizer_ = LabelBinarizer(neg_label=-1)
        Y = self.label_binarizer_.fit_transform(y).astype(np.float32)
        self.classes_ = self.label_binarizer_.classes_
        self.n_classes_ = len(self.classes_)

        self.mask_ = X.std(0) < 1e-6

        if self.n_classes_ == 1:
            self.lambda_ = np.float32(self.lambdas_[0])
            self.scale_ = np.float32(1.0)
            self.coef_ = np.zeros((1, self.n_atts_), dtype=np.float32)
            self.intercept_ = np.zeros(1, dtype=np.float32)
            self.loocv_logits_ = np.zeros((self.n_cases_, 1), dtype=np.float32)
            self.loocv_proba_ = np.ones((self.n_cases_, 1), dtype=np.float32)
            self.best_loss_ = 0.0
            self.null_loss_ = 0.0
            return self

        X_kept = X[:, ~self.mask_]
        X_aug = np.hstack((np.ones((X_kept.shape[0], 1), dtype=np.float32), X_kept))
        n, p = X_aug.shape

        if Y.shape[-1] == 1:
            Y = np.hstack((-Y, Y))

        Y_signed = Y
        target_mean = Y.mean(0)
        Y = Y - target_mean

        if n >= p:
            batch_size = 4_096
            G = np.zeros((p, p), dtype=np.float32)
            for i in range(0, n, batch_size):
                Xb = X_aug[i : i + batch_size]
                G = G + (Xb.T @ Xb)
            S2, V = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            U = (X_aug @ V) * (1.0 / S)
        else:
            G = X_aug @ X_aug.T
            S2, U = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            V = (X_aug.T @ U) * (1.0 / S)

        R = U * S
        R2 = R**2
        RTY = R.T @ Y

        best_loss = np.inf
        calibration_scale = np.float32(1.0)
        best_lambda = self.lambdas_[0]
        alpha_hat_best = None
        y_loocv_best = None

        for lambda_ in self.lambdas_:
            alpha_hat = (1.0 / (S2[:, None] + lambda_)) * RTY
            Y_hat = R @ alpha_hat
            E = Y - Y_hat
            diag_H = (R2 / (S2 + lambda_)).sum(1)
            E_loocv = E / (1.0 - diag_H[:, None]).clip(EPS)
            delta = E_loocv - E
            Y_loocv = Y_hat - delta

            if alpha_hat_best is None:
                alpha_hat_best = alpha_hat
                y_loocv_best = Y_loocv
                best_lambda = lambda_
                calibration_scale = np.float32(0.0)
                null_scale_loss = float(_log_loss(0.0, Y_signed, Y_loocv, target_mean))
                unit_loss = float(_log_loss(1.0, Y_signed, Y_loocv, target_mean))
                if np.isfinite(unit_loss) and (
                    not np.isfinite(null_scale_loss) or unit_loss <= null_scale_loss
                ):
                    calibration_scale = np.float32(1.0)
                    best_loss = unit_loss
                elif np.isfinite(null_scale_loss):
                    best_loss = null_scale_loss

            result = minimize(
                fun=_log_loss,
                x0=[1.0],
                args=(Y_signed, Y_loocv, target_mean),
                method="L-BFGS-B",
                jac="2-point",
                bounds=[(0.0, None)],
            )
            nll = float(result.fun)
            c_opt = max(0.0, float(result.x.item()))

            if np.isfinite(nll) and np.isfinite(c_opt) and nll < best_loss:
                best_loss = nll
                calibration_scale = np.float32(c_opt)
                best_lambda = lambda_
                alpha_hat_best = alpha_hat
                y_loocv_best = Y_loocv
            else:
                for c_try in (0.0, 1.0):
                    cand_loss = float(_log_loss(c_try, Y_signed, Y_loocv, target_mean))
                    if np.isfinite(cand_loss) and cand_loss < best_loss:
                        best_loss = cand_loss
                        calibration_scale = np.float32(c_try)
                        best_lambda = lambda_
                        alpha_hat_best = alpha_hat
                        y_loocv_best = Y_loocv

        self.scale_ = calibration_scale
        self.lambda_ = np.float32(best_lambda)
        reference_coef = self.scale_ * (V @ alpha_hat_best)
        self.intercept_ = (target_mean + reference_coef[0]).astype(np.float32)
        self.coef_ = np.zeros((self.n_classes_, self.n_atts_), dtype=np.float32)
        self.coef_[:, ~self.mask_] = reference_coef[1:].T

        self.loocv_logits_ = (self.scale_ * y_loocv_best + target_mean).astype(
            np.float32
        )
        self.loocv_proba_ = _softmax(self.loocv_logits_).astype(np.float32)
        self.best_loss_ = float(
            -np.log(np.clip((Y_signed * self.loocv_proba_).max(1), 1e-38, 1.0)).sum()
        )
        _, counts = np.unique(y, return_counts=True)
        priors = counts / counts.sum()
        self.null_loss_ = float(
            -len(y) * np.sum(priors * np.log(np.clip(priors, EPS, 1.0)))
        )
        return self

    def decision_logits(self, X):
        """Return calibrated class logits of shape ``(n_cases, n_classes_)``."""
        check_is_fitted(self)
        X = _check_sklearn_X(self, X)
        X = _validate_data(
            self, X=X, reset=False, accept_sparse=False, dtype=np.float32
        )
        if self.n_classes_ == 1:
            return np.zeros((X.shape[0], 1), dtype=np.float32)
        return (X @ self.coef_.T + self.intercept_).astype(np.float32)

    def predict_proba(self, X):
        """Predict calibrated class probabilities for ``X``."""
        check_is_fitted(self)
        X = _check_sklearn_X(self, X)
        X = _validate_data(
            self, X=X, reset=False, accept_sparse=False, dtype=np.float32
        )
        if self.n_classes_ == 1:
            return np.ones((X.shape[0], 1), dtype=np.float32)
        return _softmax(X @ self.coef_.T + self.intercept_).astype(np.float32)

    def predict(self, X):
        """Predict class labels for ``X``."""
        return self.classes_[self.predict_proba(X).argmax(1)]


class _PrevalidatedRidgeRegressor(RegressorMixin, BaseEstimator):
    """Closed-form ``float32`` eigendecomposition LOO ridge regressor.

    Parameters
    ----------
    lambdas : array-like or None, default=None
        Positive ridge regularisation grid. Defaults to ``np.logspace(-3, 3, 10)``.
    """

    def __init__(self, lambdas=None):
        self.lambdas = lambdas

    def fit(self, X, y):
        """Fit LOO-tuned ridge regressor on 2D features ``X`` and target ``y``."""
        X = _check_sklearn_X(self, X)
        X, y = _validate_data(
            self,
            X=X,
            y=y,
            ensure_min_samples=2,
            accept_sparse=False,
            dtype=np.float32,
            y_numeric=True,
        )
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values.")
        if not np.isfinite(np.vdot(X, X)):
            raise ValueError(
                "X sum-of-squares overflowed float32; scale features before fitting."
            )

        self.lambdas_ = _validate_lambdas(self.lambdas)
        self.n_cases_, self.n_atts_ = X.shape
        self.mask_ = X.std(0) < 1e-6

        y_mean = float(y.mean())
        self.y_mean_ = y_mean
        self.null_mse_ = float(np.var(y))
        n = self.n_cases_

        X_kept = X[:, ~self.mask_]
        if X_kept.shape[1] == 0:
            denom = max(1.0 - 1.0 / n, float(EPS))
            e_loocv = (y - y_mean) / denom
            self.lambda_ = np.float32(self.lambdas_[0])
            self.coef_ = np.zeros(self.n_atts_, dtype=np.float32)
            self.intercept_ = np.float32(y_mean)
            self.best_mse_ = float(np.mean(e_loocv**2))
            self.loocv_predictions_ = (y - e_loocv).astype(np.float64)
            return self

        x_mean = X_kept.mean(0)
        X_c = X_kept - x_mean
        y_c = (y - y_mean).astype(np.float32)
        _, p = X_c.shape

        if n >= p:
            batch_size = 4_096
            G = np.zeros((p, p), dtype=np.float32)
            for i in range(0, n, batch_size):
                Xb = X_c[i : i + batch_size]
                G = G + (Xb.T @ Xb)
            S2, V = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            U = (X_c @ V) * (1.0 / S)
        else:
            G = X_c @ X_c.T
            S2, U = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            V = (X_c.T @ U) * (1.0 / S)

        R = U * S
        R2 = R**2
        RTy = R.T @ y_c

        best_mse = np.inf
        best_lambda = self.lambdas_[0]
        alpha_hat_best = None
        e_loocv_best = None

        for lambda_ in self.lambdas_:
            alpha_hat = RTy / (S2 + lambda_)
            y_hat = R @ alpha_hat
            diag_H = (1.0 / n) + (R2 / (S2 + lambda_)).sum(1)
            e_loocv = (y_c - y_hat) / np.clip(1.0 - diag_H, EPS, None)
            mse = float(np.mean(e_loocv.astype(np.float64) ** 2))

            if alpha_hat_best is None or (np.isfinite(mse) and mse < best_mse):
                best_mse = mse if np.isfinite(mse) else best_mse
                best_lambda = lambda_
                alpha_hat_best = alpha_hat
                e_loocv_best = e_loocv

        coef_kept = V @ alpha_hat_best
        self.coef_ = np.zeros(self.n_atts_, dtype=np.float32)
        self.coef_[~self.mask_] = coef_kept
        self.intercept_ = np.float32(
            y_mean - float(x_mean.astype(np.float64) @ coef_kept.astype(np.float64))
        )
        self.lambda_ = np.float32(best_lambda)
        self.best_mse_ = float(best_mse)
        self.loocv_predictions_ = (y - e_loocv_best.astype(np.float64)).astype(
            np.float64
        )
        return self

    def predict(self, X):
        """Predict continuous target values for ``X``."""
        check_is_fitted(self)
        X = _check_sklearn_X(self, X)
        X = _validate_data(
            self, X=X, reset=False, accept_sparse=False, dtype=np.float32
        )
        return X.astype(np.float64) @ self.coef_.astype(np.float64) + float(
            self.intercept_
        )


def _fit_legacy_ridge_classifier(X, y):
    """Fit aeon ``Arsenal``-style ``RidgeClassifierCV`` with binary LOO accuracy fix."""
    with _quiet_ridge_warnings():
        ridge = RidgeClassifierCV(
            alphas=_RIDGE_ALPHAS,
            scoring="accuracy",
            store_cv_results=len(np.unique(y)) == 2,
        ).fit(X, y)
        cv_results = getattr(ridge, "cv_results_", None)
        if cv_results is None or cv_results.ndim != 3 or cv_results.shape[1] != 1:
            return ridge

        positive = (y == ridge.classes_[1])[:, None]
        accuracies = ((cv_results[:, 0, :] > 0) == positive).mean(axis=0)
        best = int(np.argmax(accuracies))
        binary = RidgeClassifier(alpha=_RIDGE_ALPHAS[best]).fit(X, y)
    binary.best_score_ = float(accuracies[best])
    binary.alpha_ = _RIDGE_ALPHAS[best]
    return binary


def _classifier_member_weight(head, y_ind, weight_metric="nll_skill", weight_power=4.0):
    """Compute LOO skill or LOO accuracy ensemble weight for a fitted PreVal head."""
    if weight_metric == "nll_skill":
        if head.null_loss_ > 0:
            skill = max(1e-6, 1.0 - head.best_loss_ / head.null_loss_)
            return float(skill**weight_power)
        return 1.0
    if weight_metric == "loocv_acc":
        acc = float(np.mean(head.loocv_proba_.argmax(axis=1) == y_ind))
        return float(max(1e-6, acc) ** weight_power)
    raise ValueError(
        f"Unknown weight_metric={weight_metric!r}. Choose 'nll_skill' or 'loocv_acc'."
    )


def _regressor_member_weight(head, weight_power=4.0):
    """Compute LOO MSE-skill ensemble weight for a fitted PreVal regressor head."""
    if head.null_mse_ > 0:
        skill = max(1e-6, 1.0 - head.best_mse_ / head.null_mse_)
        return float(skill**weight_power)
    return 1.0


def _apply_prior_correction(probas, class_prior, prior_correction):
    """Apply post-fit ``HIVECOTEV2`` class prior correction to probability rows."""
    if prior_correction < 0:
        raise ValueError(
            f"prior_correction must be non-negative, got {prior_correction}."
        )
    probas = np.asarray(probas, dtype=np.float64)
    if prior_correction > 0 and class_prior is not None and probas.shape[1] > 1:
        probas = probas / (np.clip(class_prior, EPS, 1.0) ** prior_correction)
    sums = probas.sum(axis=1, keepdims=True)
    zero_rows = (sums <= 0).ravel()
    if np.any(zero_rows):
        probas = probas.copy()
        probas[zero_rows] = 1.0 / probas.shape[1]
        sums[zero_rows] = 1.0
    return probas / sums


def _combine_weighted_probas(
    probas_list, weights, n_classes, class_prior=None, prior_correction=0.0
):
    """Combine member probability arrays with ``weights`` and ``prior_correction``."""
    if prior_correction < 0:
        raise ValueError(
            f"prior_correction must be non-negative, got {prior_correction}."
        )
    n_cases = probas_list[0].shape[0]
    if n_classes == 1:
        return np.ones((n_cases, 1), dtype=np.float64)

    dists = np.zeros((n_cases, n_classes), dtype=np.float64)
    w_sum = 0.0
    for prob, w in zip(probas_list, weights):
        dists += float(w) * np.asarray(prob, dtype=np.float64)
        w_sum += float(w)

    if w_sum <= 0:
        dists[:] = 1.0 / n_classes
    else:
        dists /= w_sum

    return _apply_prior_correction(dists, class_prior, prior_correction)


def _probas_to_labels(probas, classes, random_state):
    """Convert class probabilities to labels using seeded tie-breaking."""
    rng = check_random_state(random_state)
    return np.array(
        [
            classes[int(rng.choice(np.flatnonzero(prob == prob.max())))]
            for prob in probas
        ],
        dtype=classes.dtype,
    )


def _combine_weighted_predictions(preds_list, weights):
    """Combine member 1D regression prediction arrays using ``weights``."""
    n_cases = len(preds_list[0])
    out = np.zeros(n_cases, dtype=np.float64)
    w_sum = 0.0
    for pred, w in zip(preds_list, weights):
        out += float(w) * np.asarray(pred, dtype=np.float64)
        w_sum += float(w)
    if w_sum <= 0:
        return np.mean(preds_list, axis=0).astype(np.float64)
    return out / w_sum


class _GlobalScaleScaler(TransformerMixin, BaseEstimator):
    """Column-centring scaler with shared global std to preserve member shrinkage."""

    def fit(self, X, y=None):
        """Compute per-column mean and global scalar standard deviation."""
        X64 = np.asarray(X, dtype=np.float64)
        self.mean_ = X64.mean(axis=0, keepdims=True)
        std = float((X64 - self.mean_).std())
        self.scale_ = std if (np.isfinite(std) and std > 1e-6) else 1.0
        return self

    def transform(self, X):
        """Centre columns and divide by the fitted global standard deviation."""
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_).astype(
            np.float32
        )


def _centre_logits(logits, clip_val=6.0):
    """Row-centre and softly bound logits for Level-2 meta-stacking."""
    logits = np.asarray(logits, dtype=np.float32)
    centred = logits - logits.mean(axis=-1, keepdims=True)
    if clip_val is not None:
        return np.clip(centred, -clip_val, clip_val)
    return centred


def _fit_level2_classifier_stacker(heads, y, n_classes):
    """Fit Level-2 ``_PrevalidatedRidgeClassifier`` on centred LOO member logits."""
    n_cases = len(y)
    if n_classes <= 1 or n_cases < 10:
        return None, None
    meta_X = np.hstack([_centre_logits(h.loocv_logits_) for h in heads])
    meta_scaler = _GlobalScaleScaler()
    meta_X_scaled = meta_scaler.fit_transform(meta_X)
    scale_mult = max(1.0, meta_X_scaled.shape[1] / 8.0)
    lambdas = (np.logspace(0.5, 4.5, 9) * scale_mult).astype(np.float32)
    meta_clf = _PrevalidatedRidgeClassifier(lambdas=lambdas).fit(meta_X_scaled, y)
    return meta_scaler, meta_clf


def _fit_level2_regressor_stacker(heads, y):
    """Fit Level-2 ``_PrevalidatedRidgeRegressor`` on LOO member predictions."""
    n_cases = len(y)
    if n_cases < 10 or float(np.var(y)) <= 0.0:
        return None, None
    meta_X = np.column_stack([h.loocv_predictions_.astype(np.float32) for h in heads])
    meta_scaler = _GlobalScaleScaler()
    meta_X_scaled = meta_scaler.fit_transform(meta_X)
    scale_mult = max(1.0, len(heads) / 8.0)
    lambdas = (np.logspace(0.5, 4.5, 9) * scale_mult).astype(np.float32)
    meta_reg = _PrevalidatedRidgeRegressor(lambdas=lambdas).fit(meta_X_scaled, y)
    return meta_scaler, meta_reg


class _KGSparseScaler(TransformerMixin, BaseEstimator):
    """Double-precision Hydra sparse scaler supporting non-negative or signed counts."""

    def __init__(self, mask=True, exponent=4, signed=False):
        self.mask = mask
        self.exponent = exponent
        self.signed = signed

    def _transform_raw(self, X):
        X64 = np.asarray(X, dtype=np.float64)
        if self.signed:
            return np.sign(X64) * np.sqrt(np.abs(X64))
        return np.sqrt(np.maximum(X64, 0.0))

    def fit(self, X, y=None):
        """Fit sparse scaler statistics in double precision."""
        Xs = self._transform_raw(X)
        epsilon = (Xs == 0).mean(0) ** self.exponent + 1e-8
        self.mu_ = Xs.mean(0)
        ddof = 1 if len(Xs) > 1 else 0
        self.sigma_ = Xs.std(0, ddof=ddof) + epsilon
        return self

    def transform(self, X):
        """Apply fitted sparse scaling and cast to ``float32``."""
        Xs = self._transform_raw(X)
        if self.mask:
            out = ((Xs - self.mu_) * (Xs != 0)) / self.sigma_
        else:
            out = (Xs - self.mu_) / self.sigma_
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)


def _clean_3d_series(X, min_length=1):
    """Replace NaNs with zeros, cast to ``float64``, and right-pad if shorter."""
    Xc = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if Xc.shape[2] < min_length:
        Xc = np.pad(Xc, ((0, 0), (0, 0), (0, min_length - Xc.shape[2])))
    return Xc


def _fit_series_scaler(X, mode):
    """Fit per-series or dataset-channel scaling parameters on 3D ``X``."""
    if mode in ("none", "instance_znorm"):
        return {"mode": mode}
    if mode == "dataset_channel_znorm":
        mean = X.mean(axis=(0, 2), keepdims=True)
        std = X.std(axis=(0, 2), keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        return {"mode": mode, "mean": mean, "std": std}
    raise ValueError(f"Unknown scaling mode: {mode!r}")


def _apply_series_scaler(X, scaler_state):
    """Apply fitted series scaling mode to 3D ``X``."""
    mode = scaler_state["mode"]
    if mode == "none":
        return X
    if mode == "instance_znorm":
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True)
        return (X - mean) / np.where(std < 1e-8, 1.0, std)
    if mode == "dataset_channel_znorm":
        return (X - scaler_state["mean"]) / scaler_state["std"]
    raise ValueError(f"Unknown scaling mode: {mode!r}")


def _channel_scale_anchors(X, max_channels=64):
    """Extract per-channel ``(mean, std)`` anchors so regression retains amplitude."""
    n_cases, n_channels, _ = X.shape
    if n_channels <= max_channels:
        X_sub = X
    else:
        idx = np.linspace(0, n_channels - 1, max_channels, dtype=int)
        X_sub = X[:, idx, :]
    means = X_sub.mean(axis=-1).astype(np.float32)
    stds = X_sub.std(axis=-1).astype(np.float32)
    return np.hstack((means, stds))


def _extract_view(X, view_name, min_length=9):
    """Compute 3D signal representation view padded to at least ``min_length``."""
    if view_name == "raw":
        return _clean_3d_series(X, min_length=min_length)
    if view_name == "diff1":
        Xp = _clean_3d_series(X, min_length=min_length + 1)
        return np.diff(Xp, n=1, axis=-1)
    if view_name == "hilbert":
        Xp = _clean_3d_series(X, min_length=min_length)
        return -np.imag(sp_hilbert(Xp, axis=-1))
    if view_name == "fft":
        Xp = _clean_3d_series(X, min_length=min_length)
        power = np.abs(np.fft.rfft(Xp, axis=-1)) ** 2
        spec = 0.5 * np.log(power + 1e-16)
        if spec.shape[2] < min_length:
            spec = np.pad(spec, ((0, 0), (0, 0), (0, min_length - spec.shape[2])))
        return spec
    raise ValueError(f"Unknown representation view: {view_name!r}")


def _compute_channel_relevance_clf(X, y_ind, n_classes):
    """Compute channel relevance simplex ``r`` from MAD-clipped class prototypes."""
    n_channels, n_timepoints = X.shape[1], X.shape[2]
    if n_channels <= 1 or n_classes <= 1:
        return np.ones(n_channels, dtype=np.float64) / max(1, n_channels)

    Xc = _clean_3d_series(X, min_length=1)
    ch_mean = Xc.mean(axis=(0, 2), keepdims=True)
    ch_std = Xc.std(axis=(0, 2), keepdims=True)
    Xn = (Xc - ch_mean) / np.where(ch_std < 1e-8, 1.0, ch_std)

    prototypes = np.zeros((n_classes, n_channels, n_timepoints), dtype=np.float64)
    valid_classes = []
    for c in range(n_classes):
        sub = Xn[y_ind == c]
        if len(sub) == 0:
            continue
        valid_classes.append(c)
        if len(sub) <= 2:
            prototypes[c] = sub.mean(axis=0)
        else:
            med = np.median(sub, axis=0)
            mad_val = median_abs_deviation(sub, axis=0)
            clipped = np.clip(sub, med - 0.5 * mad_val, med + 0.5 * mad_val)
            prototypes[c] = clipped.mean(axis=0)

    scores = np.zeros(n_channels, dtype=np.float64)
    for idx_a in range(len(valid_classes)):
        for idx_b in range(idx_a + 1, len(valid_classes)):
            ca, cb = valid_classes[idx_a], valid_classes[idx_b]
            scores += np.linalg.norm(prototypes[ca] - prototypes[cb], axis=-1)

    s_std = float(scores.std())
    if not np.isfinite(s_std) or s_std < 1e-12:
        return np.ones(n_channels, dtype=np.float64) / n_channels

    z = np.clip(1.5 * (scores - scores.mean()) / s_std, -20.0, 20.0)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    probs = np.maximum(probs, 1e-3 / n_channels)
    return probs / probs.sum()


def _compute_channel_relevance_reg(X, y):
    """Compute channel relevance simplex ``r`` from target summary correlations."""
    n_channels = X.shape[1]
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    y_std = float(y64.std())
    if n_channels <= 1 or not np.isfinite(y_std) or y_std < 1e-12:
        return np.ones(n_channels, dtype=np.float64) / max(1, n_channels)

    Xc = _clean_3d_series(X, min_length=2)
    s_mean = Xc.mean(axis=-1)
    s_std = Xc.std(axis=-1)
    s_dstd = np.diff(Xc, axis=-1).std(axis=-1)
    s_ptp = Xc.max(axis=-1) - Xc.min(axis=-1)

    yc = (y64 - y64.mean()) / y_std
    scores = np.zeros(n_channels, dtype=np.float64)
    for mat in (s_mean, s_std, s_dstd, s_ptp):
        mc = mat - mat.mean(axis=0, keepdims=True)
        mstd = mc.std(axis=0)
        valid = mstd > 1e-12
        corr = np.zeros(n_channels, dtype=np.float64)
        if np.any(valid):
            num = (yc[:, None] * mc[:, valid]).mean(axis=0)
            corr[valid] = np.abs(num / mstd[valid])
        scores += corr

    sc_std = float(scores.std())
    if not np.isfinite(sc_std) or sc_std < 1e-12:
        return np.ones(n_channels, dtype=np.float64) / n_channels

    z = np.clip(1.5 * (scores - scores.mean()) / sc_std, -20.0, 20.0)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    probs = np.maximum(probs, 1e-3 / n_channels)
    return probs / probs.sum()


def _sample_channel_slots(
    n_slots,
    n_channels,
    rng,
    relevance=None,
    diff_pair_prob=0.0,
    max_channels_per_slot=9,
):
    """Sample flat Numba channel-combination arrays for ``n_slots`` kernel slots."""
    if n_channels == 1:
        return (
            np.ones(n_slots, dtype=np.int32),
            np.zeros(n_slots, dtype=np.int32),
            np.ones(n_slots, dtype=np.float32),
        )

    max_k = min(n_channels, max_channels_per_slot)
    max_exp = np.log2(max_k + 1)
    slot_n_ch = np.empty(n_slots, dtype=np.int32)
    idx_list = []
    w_list = []

    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    for s in range(n_slots):
        if n_channels >= 2 and diff_pair_prob > 0.0 and rng.rand() < diff_pair_prob:
            chs = rng.choice(n_channels, size=2, replace=False, p=relevance)
            slot_n_ch[s] = 2
            idx_list.append(chs.astype(np.int32))
            w_list.append(np.array([inv_sqrt2, -inv_sqrt2], dtype=np.float32))
        else:
            k_ch = int(2 ** rng.uniform(0.0, max_exp))
            k_ch = min(max(1, k_ch), max_k)
            chs = rng.choice(n_channels, size=k_ch, replace=False, p=relevance)
            slot_n_ch[s] = k_ch
            idx_list.append(chs.astype(np.int32))
            scale = np.float32(1.0 / np.sqrt(k_ch))
            w_list.append(np.full(k_ch, scale, dtype=np.float32))

    return (
        slot_n_ch,
        np.concatenate(idx_list).astype(np.int32),
        np.concatenate(w_list).astype(np.float32),
    )


def _fit_dilations_generic(
    input_length, n_features_budget, n_kernels, kernel_length, max_dilations=32
):
    """Compute log-spaced dilations and bias counts per dilation for a fixed bank."""
    n_features_per_kernel = max(1, n_features_budget // n_kernels)
    true_max_dilations = min(n_features_per_kernel, max_dilations)
    multiplier = n_features_per_kernel / true_max_dilations

    max_exponent = max(0.0, np.log2((input_length - 1) / (kernel_length - 1)))
    dilations, n_features_per_dilation = np.unique(
        np.logspace(0, max_exponent, true_max_dilations, base=2).astype(np.int32),
        return_counts=True,
    )
    n_features_per_dilation = (n_features_per_dilation * multiplier).astype(np.int32)

    remainder = n_features_per_kernel - int(np.sum(n_features_per_dilation))
    i = 0
    while remainder > 0:
        n_features_per_dilation[i] += 1
        remainder -= 1
        i = (i + 1) % len(n_features_per_dilation)

    return dilations, n_features_per_dilation


def _quantiles_golden(n):
    """Generate ``n`` low-discrepancy golden-ratio quantile points in ``(0, 1)``."""
    phi = (np.sqrt(5.0) + 1.0) / 2.0
    return np.array([((i * phi) % 1.0) for i in range(1, n + 1)], dtype=np.float32)


def _make_fpe_poses(n_columns, max_timepoints, beta, seed):
    """Generate sinusoidal FPE encodings of shape ``(n_columns, max_timepoints)``."""
    from tsml_eval.estimators.classification.convolution_based._hdc_utils import (
        _fpe_poses,
    )

    dim = max(2 * ((n_columns + 3) // 2) + 4, 16)
    return _fpe_poses(
        n_timepoints=max_timepoints,
        beta=float(beta),
        dim=dim,
        seed=int(seed),
        n_columns=n_columns,
    )


@njit(fastmath=True, cache=True)
def _project_slot_1d(X_case, c_start, c_count, ch_idx, ch_weights, out_1d):
    """Project ``c_count`` channels of ``X_case`` into ``out_1d``."""
    length = X_case.shape[1]
    if c_count == 1 and ch_weights[c_start] == 1.0:
        ch = ch_idx[c_start]
        for t in range(length):
            out_1d[t] = X_case[ch, t]
        return

    for t in range(length):
        acc = 0.0
        for j in range(c_count):
            acc += ch_weights[c_start + j] * X_case[ch_idx[c_start + j], t]
        out_1d[t] = acc


@njit(fastmath=True, cache=True)
def _convolve_shift_6(A, G, padded_length, dilation, padding):
    """Shift-add length-6 binary convolution components."""
    C_alpha = np.zeros(padded_length, dtype=np.float64)
    C_alpha[:] = A
    C_gamma = np.zeros((6, padded_length), dtype=np.float64)
    C_gamma[3] = G

    start = dilation
    end = padded_length - padding
    for gamma_index in range(3):
        C_alpha[-end:] = C_alpha[-end:] + A[:end]
        C_gamma[gamma_index, -end:] = G[:end]
        end += dilation
    for gamma_index in range(4, 6):
        C_alpha[:-start] = C_alpha[:-start] + A[start:]
        C_gamma[gamma_index, :-start] = G[start:]
        start += dilation
    return C_alpha, C_gamma


@njit(fastmath=True, cache=True)
def _fit_kg6_biases(
    X,
    dilations,
    n_features_per_dilation,
    quantiles,
    slot_n_ch,
    slot_ch_idx,
    slot_ch_weights,
    ind1,
    ind2,
    ind3,
    ind4,
    ind5,
    seed,
):
    """Fit bias quantiles for the 62-kernel length-6 competing bank on 3D ``X``."""
    if seed >= 0:
        np.random.seed(seed)

    n_cases, _, raw_len = X.shape
    n_dilations = len(dilations)
    n_features = 62 * np.sum(n_features_per_dilation)
    biases = np.zeros(n_features, dtype=np.float32)
    f_start = 0
    slot_idx = 0
    c_start = 0
    x_buf = np.zeros(raw_len, dtype=np.float64)

    for d_idx in range(n_dilations):
        dilation = dilations[d_idx]
        padded_len = raw_len + dilation
        padding = (6 * dilation) // 2
        n_feat_d = n_features_per_dilation[d_idx]

        A = np.zeros(padded_len, dtype=np.float64)
        G = np.zeros(padded_len, dtype=np.float64)

        # Group 1 (6 kernels)
        c_cnt = slot_n_ch[slot_idx]
        for k in range(6):
            f_end = f_start + n_feat_d
            _project_slot_1d(
                X[np.random.randint(n_cases)],
                c_start,
                c_cnt,
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            A[:-dilation] = -x_buf
            G[:-dilation] = 6.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            C = (C_alpha + C_gamma[ind1[k]]).astype(np.float32)
            biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
            f_start = f_end
        c_start += c_cnt
        slot_idx += 1

        # Group 2 (15 kernels)
        c_cnt = slot_n_ch[slot_idx]
        for k in range(15):
            f_end = f_start + n_feat_d
            _project_slot_1d(
                X[np.random.randint(n_cases)],
                c_start,
                c_cnt,
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            A[:-dilation] = -x_buf
            G[:-dilation] = 3.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            i0, i1 = ind2[k]
            C = (C_alpha + C_gamma[i0] + C_gamma[i1]).astype(np.float32)
            biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
            f_start = f_end
        c_start += c_cnt
        slot_idx += 1

        # Group 3 (20 kernels)
        c_cnt = slot_n_ch[slot_idx]
        for k in range(20):
            f_end = f_start + n_feat_d
            _project_slot_1d(
                X[np.random.randint(n_cases)],
                c_start,
                c_cnt,
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            A[:-dilation] = -x_buf
            G[:-dilation] = 2.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            i0, i1, i2 = ind3[k]
            C = (C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]).astype(np.float32)
            biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
            f_start = f_end
        c_start += c_cnt
        slot_idx += 1

        # Group 4 (15 kernels)
        c_cnt = slot_n_ch[slot_idx]
        for k in range(15):
            f_end = f_start + n_feat_d
            _project_slot_1d(
                X[np.random.randint(n_cases)],
                c_start,
                c_cnt,
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            A[:-dilation] = -2.0 * x_buf
            G[:-dilation] = 3.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            i0, i1, i2, i3 = ind4[k]
            C = (
                C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2] + C_gamma[i3]
            ).astype(np.float32)
            biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
            f_start = f_end
        c_start += c_cnt
        slot_idx += 1

        # Group 5 (6 kernels)
        c_cnt = slot_n_ch[slot_idx]
        for k in range(6):
            f_end = f_start + n_feat_d
            _project_slot_1d(
                X[np.random.randint(n_cases)],
                c_start,
                c_cnt,
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            A[:-dilation] = -5.0 * x_buf
            G[:-dilation] = 6.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            i0, i1, i2, i3, i4 = ind5[k]
            C = (
                C_alpha
                + C_gamma[i0]
                + C_gamma[i1]
                + C_gamma[i2]
                + C_gamma[i3]
                + C_gamma[i4]
            ).astype(np.float32)
            biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
            f_start = f_end
        c_start += c_cnt
        slot_idx += 1

    return biases


@njit(fastmath=True, cache=True)
def _pool_selected_ops(
    C,
    lo,
    hi,
    f_start,
    n_feat_d,
    n_features,
    biases,
    pool_codes,
    use_fpe,
    poses,
    out_row,
):
    """Pool ``C[lo:hi]`` across requested ``pool_codes`` into ``out_row``."""
    c_len = hi - lo
    n_ops = len(pool_codes)
    if c_len <= 0 or n_ops == 0:
        return

    for fc in range(n_feat_d):
        f_idx = f_start + fc
        bias = biases[f_idx]
        ppv = 0
        ppv_fpe = np.float32(0.0)
        last_val = 0
        max_stretch = 0.0
        mean_index = 0
        mean = 0.0
        zero_count = 0

        for j in range(c_len):
            t_idx = lo + j
            val = C[t_idx]
            if j < c_len - 1:
                nxt = C[t_idx + 1]
                if (val > bias and nxt < bias) or (val < bias and nxt > bias):
                    zero_count += 1
            if val > bias:
                ppv += 1
                if use_fpe:
                    ppv_fpe += poses[f_idx, t_idx]
                mean_index += j
                mean += val + bias
            elif val < bias:
                stretch = j - last_val
                if stretch > max_stretch:
                    max_stretch = stretch
                last_val = j
        stretch = c_len - 1 - last_val
        if stretch > max_stretch:
            max_stretch = stretch

        for op_i in range(n_ops):
            code = pool_codes[op_i]
            col = f_idx + op_i * n_features
            if code == 0:  # PPV
                if use_fpe:
                    out_row[col] = ppv_fpe / c_len
                else:
                    out_row[col] = ppv / c_len
            elif code == 1:  # MPV
                out_row[col] = mean / ppv if ppv > 0 else 0.0
            elif code == 2:  # LSPV
                out_row[col] = max_stretch
            elif code == 3:  # MIPV
                out_row[col] = mean_index / ppv if ppv > 0 else -1.0
            elif code == 4:  # ZCR
                out_row[col] = zero_count / c_len


@njit(fastmath=True, cache=True)
def _update_competing_extrema(C, k_idx, C_max, C_min, C_max_idx, C_min_idx):
    """Track per-timepoint winning max and min kernel indices within a group."""
    c_len = C.shape[0]
    for j in range(c_len):
        val = C[j]
        if C_max[j] <= val:
            C_max[j] = val
            C_max_idx[j] = k_idx
        if C_min[j] >= val:
            C_min[j] = val
            C_min_idx[j] = k_idx


@njit(fastmath=True, parallel=True, cache=True)
def _transform_kg6_configurable(
    X,
    dilations,
    n_features_per_dilation,
    biases,
    slot_n_ch,
    slot_ch_idx,
    slot_ch_weights,
    pool_codes,
    include_competing,
    use_fpe,
    pool_poses,
    hydra_poses,
    ind1,
    ind2,
    ind3,
    ind4,
    ind5,
):
    """Apply configurable multivariate length-6 shift-add and competing transform."""
    n_cases, _, raw_len = X.shape
    n_kernels = 62
    n_dilations = len(dilations)
    n_features = n_kernels * np.sum(n_features_per_dilation)
    n_ops = len(pool_codes)

    features_pool = np.zeros((n_cases, n_ops * n_features), dtype=np.float32)
    n_hydra_cols = (2 * n_kernels * n_dilations) if include_competing else 0
    features_hydra = np.zeros((n_cases, n_hydra_cols), dtype=np.float32)

    slot_offsets = np.zeros(len(slot_n_ch), dtype=np.int32)
    acc_off = 0
    for s in range(len(slot_n_ch)):
        slot_offsets[s] = acc_off
        acc_off += slot_n_ch[s]

    for c in prange(n_cases):
        Xc = X[c]
        x_buf = np.zeros(raw_len, dtype=np.float64)
        f_start = 0
        h_idx = 0
        slot_idx = 0

        for d_idx in range(n_dilations):
            dilation = dilations[d_idx]
            padded_len = raw_len + dilation
            padding = (6 * dilation) // 2
            n_feat_d = n_features_per_dilation[d_idx]

            A = np.zeros(padded_len, dtype=np.float64)
            G = np.zeros(padded_len, dtype=np.float64)

            # Group 1 (6)
            C_max_1 = np.full(padded_len, -np.inf, dtype=np.float64)
            C_min_1 = np.full(padded_len, np.inf, dtype=np.float64)
            C_max_idx_1 = np.zeros(padded_len, dtype=np.int32)
            C_min_idx_1 = np.zeros(padded_len, dtype=np.int32)
            _project_slot_1d(
                Xc,
                slot_offsets[slot_idx],
                slot_n_ch[slot_idx],
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            slot_idx += 1
            A[:-dilation] = -x_buf
            G[:-dilation] = 6.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            for k in range(6):
                C = (C_alpha + C_gamma[ind1[k]]).astype(np.float32)
                if include_competing:
                    _update_competing_extrema(
                        C, k, C_max_1, C_min_1, C_max_idx_1, C_min_idx_1
                    )
                _pool_selected_ops(
                    C,
                    0,
                    padded_len,
                    f_start,
                    n_feat_d,
                    n_features,
                    biases,
                    pool_codes,
                    use_fpe,
                    pool_poses,
                    features_pool[c],
                )
                f_start += n_feat_d

            # Group 2 (15)
            C_max_2 = np.full(padded_len, -np.inf, dtype=np.float64)
            C_min_2 = np.full(padded_len, np.inf, dtype=np.float64)
            C_max_idx_2 = np.zeros(padded_len, dtype=np.int32)
            C_min_idx_2 = np.zeros(padded_len, dtype=np.int32)
            _project_slot_1d(
                Xc,
                slot_offsets[slot_idx],
                slot_n_ch[slot_idx],
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            slot_idx += 1
            A[:-dilation] = -x_buf
            G[:-dilation] = 3.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            for k in range(15):
                i0, i1 = ind2[k]
                C = (C_alpha + C_gamma[i0] + C_gamma[i1]).astype(np.float32)
                if include_competing:
                    _update_competing_extrema(
                        C, k, C_max_2, C_min_2, C_max_idx_2, C_min_idx_2
                    )
                _pool_selected_ops(
                    C,
                    0,
                    padded_len,
                    f_start,
                    n_feat_d,
                    n_features,
                    biases,
                    pool_codes,
                    use_fpe,
                    pool_poses,
                    features_pool[c],
                )
                f_start += n_feat_d

            # Group 3 (20)
            C_max_3 = np.full(padded_len, -np.inf, dtype=np.float64)
            C_min_3 = np.full(padded_len, np.inf, dtype=np.float64)
            C_max_idx_3 = np.zeros(padded_len, dtype=np.int32)
            C_min_idx_3 = np.zeros(padded_len, dtype=np.int32)
            _project_slot_1d(
                Xc,
                slot_offsets[slot_idx],
                slot_n_ch[slot_idx],
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            slot_idx += 1
            A[:-dilation] = -x_buf
            G[:-dilation] = 2.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            for k in range(20):
                i0, i1, i2 = ind3[k]
                C = (C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]).astype(
                    np.float32
                )
                if include_competing:
                    _update_competing_extrema(
                        C, k, C_max_3, C_min_3, C_max_idx_3, C_min_idx_3
                    )
                _pool_selected_ops(
                    C,
                    0,
                    padded_len,
                    f_start,
                    n_feat_d,
                    n_features,
                    biases,
                    pool_codes,
                    use_fpe,
                    pool_poses,
                    features_pool[c],
                )
                f_start += n_feat_d

            # Group 4 (15)
            C_max_4 = np.full(padded_len, -np.inf, dtype=np.float64)
            C_min_4 = np.full(padded_len, np.inf, dtype=np.float64)
            C_max_idx_4 = np.zeros(padded_len, dtype=np.int32)
            C_min_idx_4 = np.zeros(padded_len, dtype=np.int32)
            _project_slot_1d(
                Xc,
                slot_offsets[slot_idx],
                slot_n_ch[slot_idx],
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            slot_idx += 1
            A[:-dilation] = -2.0 * x_buf
            G[:-dilation] = 3.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            for k in range(15):
                i0, i1, i2, i3 = ind4[k]
                C = (
                    C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2] + C_gamma[i3]
                ).astype(np.float32)
                if include_competing:
                    _update_competing_extrema(
                        C, k, C_max_4, C_min_4, C_max_idx_4, C_min_idx_4
                    )
                _pool_selected_ops(
                    C,
                    0,
                    padded_len,
                    f_start,
                    n_feat_d,
                    n_features,
                    biases,
                    pool_codes,
                    use_fpe,
                    pool_poses,
                    features_pool[c],
                )
                f_start += n_feat_d

            # Group 5 (6)
            C_max_5 = np.full(padded_len, -np.inf, dtype=np.float64)
            C_min_5 = np.full(padded_len, np.inf, dtype=np.float64)
            C_max_idx_5 = np.zeros(padded_len, dtype=np.int32)
            C_min_idx_5 = np.zeros(padded_len, dtype=np.int32)
            _project_slot_1d(
                Xc,
                slot_offsets[slot_idx],
                slot_n_ch[slot_idx],
                slot_ch_idx,
                slot_ch_weights,
                x_buf,
            )
            slot_idx += 1
            A[:-dilation] = -5.0 * x_buf
            G[:-dilation] = 6.0 * x_buf
            C_alpha, C_gamma = _convolve_shift_6(A, G, padded_len, dilation, padding)
            for k in range(6):
                i0, i1, i2, i3, i4 = ind5[k]
                C = (
                    C_alpha
                    + C_gamma[i0]
                    + C_gamma[i1]
                    + C_gamma[i2]
                    + C_gamma[i3]
                    + C_gamma[i4]
                ).astype(np.float32)
                if include_competing:
                    _update_competing_extrema(
                        C, k, C_max_5, C_min_5, C_max_idx_5, C_min_idx_5
                    )
                _pool_selected_ops(
                    C,
                    0,
                    padded_len,
                    f_start,
                    n_feat_d,
                    n_features,
                    biases,
                    pool_codes,
                    use_fpe,
                    pool_poses,
                    features_pool[c],
                )
                f_start += n_feat_d

            if include_competing:
                max_base = h_idx
                min_base = h_idx + n_kernels
                if use_fpe:
                    for t in range(padded_len):
                        km1 = max_base + C_max_idx_1[t]
                        kn1 = min_base + C_min_idx_1[t]
                        features_hydra[c, km1] += (
                            np.float32(C_max_1[t]) * hydra_poses[km1, t]
                        )
                        features_hydra[c, kn1] += hydra_poses[kn1, t]

                        km2 = max_base + 6 + C_max_idx_2[t]
                        kn2 = min_base + 6 + C_min_idx_2[t]
                        features_hydra[c, km2] += (
                            np.float32(C_max_2[t]) * hydra_poses[km2, t]
                        )
                        features_hydra[c, kn2] += hydra_poses[kn2, t]

                        km3 = max_base + 21 + C_max_idx_3[t]
                        kn3 = min_base + 21 + C_min_idx_3[t]
                        features_hydra[c, km3] += (
                            np.float32(C_max_3[t]) * hydra_poses[km3, t]
                        )
                        features_hydra[c, kn3] += hydra_poses[kn3, t]

                        km4 = max_base + 41 + C_max_idx_4[t]
                        kn4 = min_base + 41 + C_min_idx_4[t]
                        features_hydra[c, km4] += (
                            np.float32(C_max_4[t]) * hydra_poses[km4, t]
                        )
                        features_hydra[c, kn4] += hydra_poses[kn4, t]

                        km5 = max_base + 56 + C_max_idx_5[t]
                        kn5 = min_base + 56 + C_min_idx_5[t]
                        features_hydra[c, km5] += (
                            np.float32(C_max_5[t]) * hydra_poses[km5, t]
                        )
                        features_hydra[c, kn5] += hydra_poses[kn5, t]
                else:
                    for t in range(padded_len):
                        features_hydra[c, max_base + C_max_idx_1[t]] += np.float32(
                            C_max_1[t]
                        )
                        features_hydra[c, min_base + C_min_idx_1[t]] += 1.0
                        features_hydra[c, max_base + 6 + C_max_idx_2[t]] += np.float32(
                            C_max_2[t]
                        )
                        features_hydra[c, min_base + 6 + C_min_idx_2[t]] += 1.0
                        features_hydra[c, max_base + 21 + C_max_idx_3[t]] += np.float32(
                            C_max_3[t]
                        )
                        features_hydra[c, min_base + 21 + C_min_idx_3[t]] += 1.0
                        features_hydra[c, max_base + 41 + C_max_idx_4[t]] += np.float32(
                            C_max_4[t]
                        )
                        features_hydra[c, min_base + 41 + C_min_idx_4[t]] += 1.0
                        features_hydra[c, max_base + 56 + C_max_idx_5[t]] += np.float32(
                            C_max_5[t]
                        )
                        features_hydra[c, min_base + 56 + C_min_idx_5[t]] += 1.0
                h_idx += 2 * n_kernels

    return features_pool, features_hydra


@njit(fastmath=True, cache=True)
def _convolve_shift_9(x_1d, series_len, dilation, padding):
    """Shift-add length-9 ternary ``{-1, 2}`` convolution components on 1D signal."""
    C_alpha = np.empty(series_len, dtype=np.float32)
    for t in range(series_len):
        C_alpha[t] = -x_1d[t]
    C_gamma = np.zeros((9, series_len), dtype=np.float32)
    for t in range(series_len):
        C_gamma[4, t] = 3.0 * x_1d[t]

    start = dilation
    end = series_len - padding
    for gamma_index in range(4):
        for t in range(end):
            val = x_1d[t]
            C_alpha[series_len - end + t] += -val
            C_gamma[gamma_index, series_len - end + t] = 3.0 * val
        end += dilation
    for gamma_index in range(5, 9):
        for t in range(series_len - start):
            val = x_1d[start + t]
            C_alpha[t] += -val
            C_gamma[gamma_index, t] = 3.0 * val
        start += dilation
    return C_alpha, C_gamma


@njit(fastmath=True, cache=True)
def _fit_mr9_biases(
    X,
    dilations,
    n_features_per_dilation,
    quantiles,
    slot_n_ch,
    slot_ch_idx,
    slot_ch_weights,
    indices,
    seed,
):
    """Fit bias quantiles for the 84-kernel length-9 bank on 3D ``X``."""
    if seed >= 0:
        np.random.seed(seed)

    n_cases, _, series_len = X.shape
    n_dilations = len(dilations)
    n_features = 84 * np.sum(n_features_per_dilation)
    biases = np.zeros(n_features, dtype=np.float32)
    f_start = 0
    slot_idx = 0
    c_start = 0
    x_buf = np.zeros(series_len, dtype=np.float64)

    for d_idx in range(n_dilations):
        dilation = dilations[d_idx]
        padding = (8 * dilation) // 2
        n_feat_d = n_features_per_dilation[d_idx]

        for grp in range(12):
            c_cnt = slot_n_ch[slot_idx]
            for sub_k in range(7):
                k_idx = grp * 7 + sub_k
                f_end = f_start + n_feat_d
                _project_slot_1d(
                    X[np.random.randint(n_cases)],
                    c_start,
                    c_cnt,
                    slot_ch_idx,
                    slot_ch_weights,
                    x_buf,
                )
                C_alpha, C_gamma = _convolve_shift_9(
                    x_buf, series_len, dilation, padding
                )
                i0, i1, i2 = indices[k_idx]
                C = C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]
                biases[f_start:f_end] = np.quantile(C, quantiles[f_start:f_end])
                f_start = f_end
            c_start += c_cnt
            slot_idx += 1

    return biases


@njit(fastmath=True, parallel=True, cache=True)
def _transform_mr9_configurable(
    X,
    dilations,
    n_features_per_dilation,
    biases,
    slot_n_ch,
    slot_ch_idx,
    slot_ch_weights,
    pool_codes,
    use_fpe,
    pool_poses,
    indices,
):
    """Apply configurable multivariate length-9 84-kernel shift-add transform."""
    n_cases, _, series_len = X.shape
    n_dilations = len(dilations)
    n_features = 84 * np.sum(n_features_per_dilation)
    n_ops = len(pool_codes)

    features = np.zeros((n_cases, n_ops * n_features), dtype=np.float32)

    slot_offsets = np.zeros(len(slot_n_ch), dtype=np.int32)
    acc_off = 0
    for s in range(len(slot_n_ch)):
        slot_offsets[s] = acc_off
        acc_off += slot_n_ch[s]

    for c in prange(n_cases):
        Xc = X[c]
        x_buf = np.zeros(series_len, dtype=np.float64)
        f_start = 0
        slot_idx = 0

        for d_idx in range(n_dilations):
            _padding0 = d_idx % 2
            dilation = dilations[d_idx]
            padding = (8 * dilation) // 2
            n_feat_d = n_features_per_dilation[d_idx]

            for grp in range(12):
                _project_slot_1d(
                    Xc,
                    slot_offsets[slot_idx],
                    slot_n_ch[slot_idx],
                    slot_ch_idx,
                    slot_ch_weights,
                    x_buf,
                )
                slot_idx += 1
                C_alpha, C_gamma = _convolve_shift_9(
                    x_buf, series_len, dilation, padding
                )

                for sub_k in range(7):
                    k_idx = grp * 7 + sub_k
                    i0, i1, i2 = indices[k_idx]
                    C = C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]
                    if (_padding0 + k_idx) % 2 == 0 or series_len <= 2 * padding:
                        lo = 0
                        hi = series_len
                    else:
                        lo = padding
                        hi = series_len - padding
                    _pool_selected_ops(
                        C,
                        lo,
                        hi,
                        f_start,
                        n_feat_d,
                        n_features,
                        biases,
                        pool_codes,
                        use_fpe,
                        pool_poses,
                        features[c],
                    )
                    f_start += n_feat_d

    return features


class _ConfigurableConvBlock:
    """Reusable unsupervised length-6 (``kg6``) or length-9 (``mr9``) view block."""

    def __init__(
        self,
        engine,
        view_name,
        n_features_budget,
        pool_ops,
        include_competing=False,
        beta=0.0,
        max_dilations=32,
        relevance=None,
        diff_pair_prob=0.0,
    ):
        self.engine = engine
        self.view_name = view_name
        self.n_features_budget = n_features_budget
        self.pool_ops = tuple(pool_ops)
        self.include_competing = include_competing
        self.beta = float(beta)
        self.max_dilations = max_dilations
        self.relevance = relevance
        self.diff_pair_prob = diff_pair_prob

    def fit_transform(self, X, rng, n_jobs):
        """Fit kernel biases/scalers on 3D ``X`` and return ``float32`` features."""
        min_len = 6 if self.engine == "kg6" else 9
        Xv = _extract_view(X, self.view_name, min_length=min_len)
        n_channels, series_len = Xv.shape[1], Xv.shape[2]
        self.pool_codes_ = np.array(
            [POOL_NAME_TO_CODE[op] for op in self.pool_ops], dtype=np.int32
        )
        n_ops = max(1, len(self.pool_codes_))

        if self.engine == "kg6":
            est_dils = min(
                self.max_dilations,
                max(1, int(np.log2(max(1, (series_len - 1) / 5))) + 1),
            )
            comp_est = 62 * 2 * est_dils
            pool_budget = (
                max(62, self.n_features_budget - comp_est // 2)
                if self.include_competing
                else max(62, self.n_features_budget)
            )
            bias_budget = max(62, pool_budget // n_ops)
            self.dilations_, self.n_feat_per_dil_ = _fit_dilations_generic(
                series_len, bias_budget, 62, 6, self.max_dilations
            )
            n_slots = 5 * len(self.dilations_)
            self.slot_n_ch_, self.slot_ch_idx_, self.slot_ch_w_ = _sample_channel_slots(
                n_slots,
                n_channels,
                rng,
                relevance=self.relevance,
                diff_pair_prob=self.diff_pair_prob,
            )
            n_biases = 62 * int(np.sum(self.n_feat_per_dil_))
            quantiles = _quantiles_golden(n_biases)
            bias_seed = int(rng.randint(np.iinfo(np.int32).max))
            self.biases_ = _fit_kg6_biases(
                Xv,
                self.dilations_,
                self.n_feat_per_dil_,
                quantiles,
                self.slot_n_ch_,
                self.slot_ch_idx_,
                self.slot_ch_w_,
                KG6_IND1,
                KG6_IND2,
                KG6_IND3,
                KG6_IND4,
                KG6_IND5,
                bias_seed,
            )
            self.max_padded_len_ = int(series_len + np.max(self.dilations_))
            if self.beta > 0.0:
                fpe_seed1 = int(rng.randint(np.iinfo(np.int32).max))
                self.pool_poses_ = _make_fpe_poses(
                    n_biases, self.max_padded_len_, self.beta, fpe_seed1
                )
                if self.include_competing:
                    fpe_seed2 = int(rng.randint(np.iinfo(np.int32).max))
                    self.hydra_poses_ = _make_fpe_poses(
                        2 * 62 * len(self.dilations_),
                        self.max_padded_len_,
                        self.beta,
                        fpe_seed2,
                    )
                else:
                    self.hydra_poses_ = np.zeros((1, 1), dtype=np.float32)
            else:
                self.pool_poses_ = np.zeros((1, 1), dtype=np.float32)
                self.hydra_poses_ = np.zeros((1, 1), dtype=np.float32)
        else:
            bias_budget = max(84, self.n_features_budget // n_ops)
            self.dilations_, self.n_feat_per_dil_ = _fit_dilations_generic(
                series_len, bias_budget, 84, 9, self.max_dilations
            )
            n_slots = 12 * len(self.dilations_)
            self.slot_n_ch_, self.slot_ch_idx_, self.slot_ch_w_ = _sample_channel_slots(
                n_slots,
                n_channels,
                rng,
                relevance=self.relevance,
                diff_pair_prob=self.diff_pair_prob,
            )
            n_biases = 84 * int(np.sum(self.n_feat_per_dil_))
            quantiles = _quantiles_golden(n_biases)
            bias_seed = int(rng.randint(np.iinfo(np.int32).max))
            self.biases_ = _fit_mr9_biases(
                Xv,
                self.dilations_,
                self.n_feat_per_dil_,
                quantiles,
                self.slot_n_ch_,
                self.slot_ch_idx_,
                self.slot_ch_w_,
                MR9_INDICES,
                bias_seed,
            )
            self.max_padded_len_ = series_len
            if self.beta > 0.0:
                fpe_seed = int(rng.randint(np.iinfo(np.int32).max))
                self.pool_poses_ = _make_fpe_poses(
                    n_biases, series_len, self.beta, fpe_seed
                )
            else:
                self.pool_poses_ = np.zeros((1, 1), dtype=np.float32)

        return self._run_transform(Xv, n_jobs=n_jobs, fit_sparse=True)

    def transform(self, X, n_jobs):
        """Transform 3D ``X`` using fitted biases and sparse scalers."""
        min_len = 6 if self.engine == "kg6" else 9
        Xv = _extract_view(X, self.view_name, min_length=min_len)
        return self._run_transform(Xv, n_jobs=n_jobs, fit_sparse=False)

    def _run_transform(self, Xv, n_jobs, fit_sparse):
        use_fpe = self.beta > 0.0
        if self.engine == "kg6":
            max_pad_needed = int(Xv.shape[2] + np.max(self.dilations_))
            pool_poses = self.pool_poses_
            hydra_poses = self.hydra_poses_
            if use_fpe and max_pad_needed > pool_poses.shape[1]:
                pad_len = max_pad_needed - pool_poses.shape[1]
                pool_poses = np.pad(pool_poses, ((0, 0), (0, pad_len)), mode="edge")
                if self.include_competing:
                    hydra_poses = np.pad(
                        hydra_poses, ((0, 0), (0, pad_len)), mode="edge"
                    )

            with _numba_threads(n_jobs):
                f_pool, f_hydra = _transform_kg6_configurable(
                    Xv,
                    self.dilations_,
                    self.n_feat_per_dil_,
                    self.biases_,
                    self.slot_n_ch_,
                    self.slot_ch_idx_,
                    self.slot_ch_w_,
                    self.pool_codes_,
                    self.include_competing,
                    use_fpe,
                    pool_poses,
                    hydra_poses,
                    KG6_IND1,
                    KG6_IND2,
                    KG6_IND3,
                    KG6_IND4,
                    KG6_IND5,
                )
            f_pool = np.nan_to_num(f_pool, nan=0.0, posinf=0.0, neginf=0.0)
            if not self.include_competing:
                return f_pool
            if fit_sparse:
                self.sparse_scaler_ = _KGSparseScaler(signed=use_fpe).fit(f_hydra)
            f_hydra_scaled = self.sparse_scaler_.transform(f_hydra)
            if f_pool.shape[1] == 0:
                return f_hydra_scaled
            return np.hstack((f_pool, f_hydra_scaled))

        pool_poses = self.pool_poses_
        if use_fpe and Xv.shape[2] > pool_poses.shape[1]:
            pad_len = Xv.shape[2] - pool_poses.shape[1]
            pool_poses = np.pad(pool_poses, ((0, 0), (0, pad_len)), mode="edge")
        with _numba_threads(n_jobs):
            feat = _transform_mr9_configurable(
                Xv,
                self.dilations_,
                self.n_feat_per_dil_,
                self.biases_,
                self.slot_n_ch_,
                self.slot_ch_idx_,
                self.slot_ch_w_,
                self.pool_codes_,
                use_fpe,
                pool_poses,
                MR9_INDICES,
            )
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


@njit(fastmath=True, cache=True)
def _apply_rocket_kernel_uni_4(X, weights, length, bias, dilation, padding):
    """Apply one ROCKET kernel to a 1D series returning ``(PPV, Max, Mean, Min)``."""
    n_timepoints = len(X)
    output_length = (n_timepoints + (2 * padding)) - ((length - 1) * dilation)
    _ppv = 0
    _max = -np.inf
    _min = np.inf
    _total = 0.0
    end = (n_timepoints + padding) - ((length - 1) * dilation)

    for i in range(-padding, end):
        _sum = np.float64(bias)
        index = i
        for j in range(length):
            if -1 < index < n_timepoints:
                _sum = _sum + weights[j] * X[index]
            index = index + dilation
        if _sum > _max:
            _max = _sum
        if _sum < _min:
            _min = _sum
        if _sum > 0:
            _ppv += 1
        _total += _sum

    return (
        np.float32(_ppv / output_length),
        np.float32(_max),
        np.float32(_total / output_length),
        np.float32(_min),
    )


@njit(fastmath=True, cache=True)
def _apply_rocket_kernel_multi_4(
    X, weights, length, bias, dilation, padding, num_channel_indices, channel_indices
):
    """Apply one ROCKET kernel to a 2D series returning ``(PPV, Max, Mean, Min)``."""
    _, n_timepoints = X.shape
    output_length = (n_timepoints + (2 * padding)) - ((length - 1) * dilation)
    _ppv = 0
    _max = -np.inf
    _min = np.inf
    _total = 0.0
    end = (n_timepoints + padding) - ((length - 1) * dilation)

    for i in range(-padding, end):
        _sum = np.float64(bias)
        index = i
        for j in range(length):
            if -1 < index < n_timepoints:
                for k in range(num_channel_indices):
                    _sum = _sum + weights[k, j] * X[channel_indices[k], index]
            index = index + dilation
        if _sum > _max:
            _max = _sum
        if _sum < _min:
            _min = _sum
        if _sum > 0:
            _ppv += 1
        _total += _sum

    return (
        np.float32(_ppv / output_length),
        np.float32(_max),
        np.float32(_total / output_length),
        np.float32(_min),
    )


@njit(parallel=True, fastmath=True, cache=True)
def _apply_rocket_kernels_4(X, kernels):
    """Apply ROCKET kernels returning ``(PPV, Max, Mean, Min)`` for regression."""
    (
        weights,
        lengths,
        biases,
        dilations,
        paddings,
        n_channel_indices,
        channel_indices,
    ) = kernels
    n_cases = len(X)
    n_kernels = len(lengths)
    out = np.zeros((n_cases, n_kernels * 4), dtype=np.float32)

    for i in prange(n_cases):
        a1 = 0
        a2 = 0
        a3 = 0
        for j in range(n_kernels):
            b1 = a1 + n_channel_indices[j] * lengths[j]
            b2 = a2 + n_channel_indices[j]
            if n_channel_indices[j] == 1:
                ppv, mx, mn_val, mi = _apply_rocket_kernel_uni_4(
                    X[i][channel_indices[a2]],
                    weights[a1:b1],
                    lengths[j],
                    biases[j],
                    dilations[j],
                    paddings[j],
                )
            else:
                _w = weights[a1:b1].reshape((n_channel_indices[j], lengths[j]))
                ppv, mx, mn_val, mi = _apply_rocket_kernel_multi_4(
                    X[i],
                    _w,
                    lengths[j],
                    biases[j],
                    dilations[j],
                    paddings[j],
                    n_channel_indices[j],
                    channel_indices[a2:b2],
                )
            out[i, a3] = ppv
            out[i, a3 + 1] = mx
            out[i, a3 + 2] = mn_val
            out[i, a3 + 3] = mi
            a1 = b1
            a2 = b2
            a3 += 4
    return out


def _transform_rocket_fast(rocket, X_norm_or_raw, n_jobs, four_features=False):
    """Transform 3D series with a fitted ``Rocket`` across aeon 1.4 and 1.6+."""
    if four_features:
        X64 = np.asarray(X_norm_or_raw, dtype=np.float64)
        with _numba_threads(n_jobs):
            return _apply_rocket_kernels_4(X64, rocket.kernels)

    if hasattr(rocket, "_transform_kernels"):
        return np.asarray(rocket._transform_kernels(X_norm_or_raw), dtype=np.float32)

    with _numba_threads(n_jobs):
        return np.asarray(rocket._transform(X_norm_or_raw), dtype=np.float32)
