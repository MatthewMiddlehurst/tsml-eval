"""CADENCE (Confidence-Adaptive Dual-Expert Network) classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["CADENCEClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import (
    HydraTransformer,
    MiniRocket,
)
from aeon.utils.validation import check_n_jobs
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.fft import rfft
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _check_numba_jobs,
    _quiet_ridge_warnings,
)

# Standard normal quantiles for probabilities 5%, 25%, 50%, 75%, and 95%
_Z_QUANTILES = np.array(
    [
        -1.6448536269514722,
        -0.6744897501960817,
        0.0,
        0.6744897501960817,
        1.6448536269514722,
    ],
    dtype=np.float64,
)


@njit(fastmath=True, cache=True)
def _interval_moments_and_cf(segment, z_vals):
    """Compute moments and 5 Cornish-Fisher quantiles for a 1D interval."""
    n = len(segment)
    if n < 4:
        return np.zeros(9, dtype=np.float64)

    m1 = 0.0
    for i in range(n):
        m1 += segment[i]
    mean = m1 / n

    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for i in range(n):
        diff = segment[i] - mean
        d2 = diff * diff
        m2 += d2
        m3 += d2 * diff
        m4 += d2 * d2

    var = m2 / n
    std = np.sqrt(var + 1e-8)

    denom3 = var * std + 1e-8
    denom4 = var * var + 1e-8
    skew = (m3 / n) / denom3
    kurt = ((m4 / n) / denom4) - 3.0

    if skew > 4.0:
        skew = 4.0
    elif skew < -4.0:
        skew = -4.0

    if kurt > 8.0:
        kurt = 8.0
    elif kurt < -2.0:
        kurt = -2.0

    out = np.empty(9, dtype=np.float64)
    out[0] = mean
    out[1] = std
    out[2] = skew
    out[3] = kurt

    skew_term1 = skew / 6.0
    kurt_term = kurt / 24.0
    skew_term2 = (skew * skew) / 36.0

    for idx in range(5):
        z = z_vals[idx]
        z2 = z * z
        z3 = z2 * z
        expansion = (
            z
            + skew_term1 * (z2 - 1.0)
            + kurt_term * (z3 - 3.0 * z)
            - skew_term2 * (2.0 * z3 - 5.0 * z)
        )
        out[4 + idx] = mean + std * expansion

    return out


@njit(parallel=True, fastmath=True, cache=True)
def _extract_moment_quant_single(X_rep, max_depth, z_vals):
    """Extract dyadic interval Cornish-Fisher features up to ``max_depth``."""
    n_cases, length = X_rep.shape
    total_intervals = (1 << (max_depth + 1)) - 1
    n_features = total_intervals * 9
    features = np.zeros((n_cases, n_features), dtype=np.float64)

    for i in prange(n_cases):
        series = X_rep[i]
        for depth in range(max_depth + 1):
            n_splits = 1 << depth
            seg_len = length // n_splits
            if seg_len < 4:
                continue
            depth_offset = ((1 << depth) - 1) * 9
            for s in range(n_splits):
                start = s * seg_len
                end = length if s == n_splits - 1 else (s + 1) * seg_len
                moments_cf = _interval_moments_and_cf(series[start:end], z_vals)
                col_start = depth_offset + s * 9
                for f in range(9):
                    features[i, col_start + f] = moments_cf[f]

    return features


def _extract_moment_quant_features(X_2d, max_depth, n_threads):
    """Extract Cornish-Fisher dyadic interval features across X, dX, and d2X."""
    dX = np.diff(X_2d, axis=1)
    d2X = np.diff(dX, axis=1)

    prev_threads = get_num_threads()
    set_num_threads(n_threads)
    try:
        f_raw = _extract_moment_quant_single(X_2d, max_depth, _Z_QUANTILES)
        f_diff1 = _extract_moment_quant_single(dX, max_depth, _Z_QUANTILES)
        f_diff2 = _extract_moment_quant_single(d2X, max_depth, _Z_QUANTILES)
    finally:
        set_num_threads(prev_threads)

    return np.hstack([f_raw, f_diff1, f_diff2])


def _extract_spectral_features(X_2d, n_bands=16):
    """Extract log-spaced FFT band energies, centroid, spread, and quantiles."""
    fft_vals = np.abs(rfft(X_2d, axis=1))
    fft_len = fft_vals.shape[1]
    fft_norm = fft_vals / (np.sum(fft_vals, axis=1, keepdims=True) + 1e-8)

    features = []
    band_edges = np.logspace(0, np.log10(fft_len), n_bands + 1, dtype=int)
    band_edges[0] = 0
    band_edges = np.unique(band_edges)

    band_energies = []
    for b in range(len(band_edges) - 1):
        s_idx, e_idx = band_edges[b], band_edges[b + 1]
        if e_idx > s_idx:
            band_energies.append(
                np.sum(fft_norm[:, s_idx:e_idx], axis=1, keepdims=True)
            )
    if band_energies:
        features.append(np.hstack(band_energies))

    freq_indices = np.arange(fft_len, dtype=np.float64)
    centroid = np.sum(fft_norm * freq_indices, axis=1, keepdims=True)
    spread = np.sqrt(
        np.sum(fft_norm * ((freq_indices - centroid) ** 2), axis=1, keepdims=True)
    )
    features.append(centroid / fft_len)
    features.append(spread / fft_len)

    cum_power = np.cumsum(fft_norm, axis=1)
    quant_indices = [
        np.argmax(cum_power >= q, axis=1, keepdims=True) / fft_len
        for q in (0.25, 0.50, 0.75, 0.90)
    ]
    features.append(np.hstack(quant_indices))

    return np.hstack(features)


def _safe_validation_split(y, val_fraction=0.30, random_state=None):
    """Partition labels into train/val indices while keeping singletons in train."""
    classes, counts = np.unique(y, return_counts=True)
    rng = check_random_state(random_state)
    val_indices = []
    train_indices = []

    for c, cnt in zip(classes, counts):
        idx = np.where(y == c)[0]
        if cnt < 2:
            train_indices.extend(idx)
        else:
            n_val = max(1, int(round(cnt * val_fraction)))
            if n_val >= cnt:
                n_val = cnt - 1
            perm = rng.permutation(idx)
            val_indices.extend(perm[:n_val])
            train_indices.extend(perm[n_val:])

    return np.array(train_indices, dtype=int), np.array(val_indices, dtype=int)


class CADENCEClassifier(BaseClassifier):
    """CADENCE (Confidence-Adaptive Dual-Expert Network) classifier.

    CADENCE [1]_ is a non-neural dual-expert classifier for univariate time
    series combining two feature-extraction and classification branches via an
    internal validation meta-router:

    1. **Branch A (Convolutional Linear Expert)**: ``MiniRocket`` followed by
       ``StandardScaler`` and ``RidgeClassifierCV(alphas=np.logspace(-3, 4, 15))``,
       converting linear decision scores to posterior probabilities via softmax.
    2. **Branch B (Distributional Interval Expert)**: Concatenates competing
       dilated kernel features from ``HydraTransformer(n_kernels=8,
       n_groups=hydra_groups)``, dyadic Cornish-Fisher moment and asymptotic
       quantile summaries up to ``quant_depth`` across the raw series, first
       difference, and second difference, and real FFT log-spaced band energies,
       spectral centroid, spread, and cumulative power quantiles, classified by
       an ``ExtraTreesClassifier`` with Shannon entropy and 10% random feature
       subsampling.
    3. **Confidence-Adaptive Meta-Router**: Evaluates both experts on a class-safe
       70/30 internal validation split (preserving singleton classes in the
       training fold). Using the validation accuracy margin
       ``diff = val_A - val_B`` and threshold ``router_threshold``:

       - ``diff > router_threshold`` selects ``"pure_a"`` and prunes Branch B;
       - ``diff < -router_threshold`` selects ``"pure_b"`` and prunes Branch A;
       - ``|diff| <= router_threshold`` selects ``"blend"`` with Branch A weight
         ``w_a = clip(0.5 + 2.0 * diff, 0.15, 0.85)`` and refits both branches on
         100% of the training data.

    This follows [1]_ and the official reference implementation [2]_.

    Parameters
    ----------
    mode : {"adaptive", "pure_a", "conv", "pure_b", "interval", "fixed_blend"}, \
default="adaptive"
        Routing mode: ``"adaptive"`` runs internal 70/30 validation routing;
        ``"pure_a"`` (or ``"conv"``) fits only Branch A; ``"pure_b"`` (or
        ``"interval"``) fits only Branch B; ``"fixed_blend"`` fits both branches
        with equal ``0.5`` blend weights without validation splitting.
    router_threshold : float, default=0.08
        Validation accuracy margin threshold ``tau`` separating pure-expert
        pruning regimes from soft probability blending.
    n_kernels : int, default=10000
        Number of ``MiniRocket`` kernels in Branch A.
    hydra_groups : int, default=16
        Number of competing kernel groups per dilation in Branch B's
        ``HydraTransformer`` (with ``n_kernels=8`` per group).
    quant_depth : int, default=5
        Maximum dyadic binary-tree depth (``0 .. quant_depth``) for Cornish-Fisher
        interval moments across ``X``, ``dX``, and ``d2X``.
    n_fft_bands : int, default=16
        Number of candidate log-spaced real FFT frequency energy bands.
    n_estimators : int, default=100
        Number of trees in Branch B's ``ExtraTreesClassifier`` on the full refit
        (internal validation uses ``min(50, n_estimators)`` trees as in [2]_).
    n_jobs : int, default=1
        Number of parallel worker threads across ``MiniRocket``,
        ``HydraTransformer``, Numba dyadic feature extraction, and
        ``ExtraTreesClassifier``. ``-1`` means using all processors.
    random_state : int, RandomState instance or None, default=None
        Random seed or generator controlling kernel sampling, the internal
        validation split, and tree construction.

    Attributes
    ----------
    decision_ : str
        Selected routing regime: ``"pure_a"``, ``"pure_b"``, or ``"blend"``.
    w_a_ : float
        Posterior probability weight assigned to Branch A (``1.0`` for
        ``"pure_a"``, ``0.0`` for ``"pure_b"``).
    routing_info_ : dict
        Internal routing diagnostics dictionary.

    Notes
    -----
    Section 3.2 of [1]_ describes Branch B's Hydra block as ``16 x 8 = 128``
    features, whereas the reference code [2]_ invokes aeon's
    ``HydraTransformer(n_kernels=8, n_groups=hydra_groups)`` directly (producing
    ``2 * 8 * hydra_groups * n_dilations`` features) and evaluates Branch B on
    the internal 70/30 validation split with ``min(50, n_estimators)`` trees
    before refitting with ``n_estimators`` trees on 100% of the training set.
    This implementation matches [2]_.

    References
    ----------
    .. [1] Mapunda, Onisa. "CADENCE: A Confidence-Adaptive Dual-Expert Network
       for Fast and Accurate Time Series Classification." arXiv preprint
       arXiv:2609.35929 (2026).
    .. [2] https://github.com/onisa-jr/CADENCE

    Examples
    --------
    >>> from tsml_eval.estimators.classification.convolution_based import (
    ...     CADENCEClassifier,
    ... )
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=20, n_channels=1, random_state=0)
    >>> clf = CADENCEClassifier(
    ...     n_kernels=84, hydra_groups=2, n_estimators=10, random_state=0
    ... )  # doctest: +SKIP
    >>> clf.fit(X, y)  # doctest: +SKIP
    CADENCEClassifier(hydra_groups=2, n_estimators=10, n_kernels=84,
                      random_state=0)
    >>> y_pred = clf.predict(X)  # doctest: +SKIP
    """

    _tags = {
        "capability:multithreading": True,
        "algorithm_type": "convolution",
        "python_dependencies": "torch",
    }

    def __init__(
        self,
        mode="adaptive",
        router_threshold=0.08,
        n_kernels=10000,
        hydra_groups=16,
        quant_depth=5,
        n_fft_bands=16,
        n_estimators=100,
        n_jobs=1,
        random_state=None,
    ):
        self.mode = mode
        self.router_threshold = router_threshold
        self.n_kernels = n_kernels
        self.hydra_groups = hydra_groups
        self.quant_depth = quant_depth
        self.n_fft_bands = n_fft_bands
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _validate_params(self):
        valid_modes = {
            "adaptive",
            "pure_a",
            "conv",
            "pure_b",
            "interval",
            "fixed_blend",
        }
        if self.mode not in valid_modes:
            raise ValueError(
                f"Unknown CADENCE mode={self.mode!r}. Expected one of "
                f"{sorted(valid_modes)}."
            )
        if self.router_threshold < 0.0:
            raise ValueError(
                f"router_threshold must be >= 0, got {self.router_threshold}."
            )
        if self.n_kernels < 84:
            raise ValueError(f"n_kernels must be >= 84, got {self.n_kernels}.")
        if self.hydra_groups < 1:
            raise ValueError(f"hydra_groups must be >= 1, got {self.hydra_groups}.")
        if self.quant_depth < 0:
            raise ValueError(f"quant_depth must be >= 0, got {self.quant_depth}.")
        if self.n_fft_bands < 1:
            raise ValueError(f"n_fft_bands must be >= 1, got {self.n_fft_bands}.")
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators}.")

    @staticmethod
    def _preprocess(X):
        X_clean = np.nan_to_num(X[:, 0:1, :].astype(np.float64, copy=False), nan=0.0)
        if X_clean.shape[2] < 9:
            X_clean = np.pad(X_clean, ((0, 0), (0, 0), (0, 9 - X_clean.shape[2])))
        return X_clean

    def _fit_transform_a(self, X_3d, seed):
        self._mr = MiniRocket(
            n_kernels=self.n_kernels,
            n_jobs=self._numba_jobs,
            random_state=seed,
        )
        F = self._mr.fit_transform(X_3d)
        self._scaler_a = StandardScaler()
        return self._scaler_a.fit_transform(F)

    def _transform_a(self, X_3d):
        return self._scaler_a.transform(self._mr.transform(X_3d))

    @staticmethod
    def _hydra_to_numpy(F_h):
        if hasattr(F_h, "detach"):
            arr = F_h.detach().cpu().numpy()
        else:
            arr = np.asarray(F_h)
        return np.nan_to_num(
            arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
        )

    def _fit_transform_b(self, X_3d, seed):
        self._hydra = HydraTransformer(
            n_kernels=8,
            n_groups=self.hydra_groups,
            n_jobs=self._sklearn_jobs,
            random_state=seed,
        )
        F_h = self._hydra_to_numpy(self._hydra.fit_transform(X_3d))
        X_2d = X_3d[:, 0, :]
        F_mq = _extract_moment_quant_features(X_2d, self.quant_depth, self._numba_jobs)
        F_fft = _extract_spectral_features(X_2d, n_bands=self.n_fft_bands)
        return np.hstack([F_h, F_mq, F_fft])

    def _transform_b(self, X_3d):
        F_h = self._hydra_to_numpy(self._hydra.transform(X_3d))
        X_2d = X_3d[:, 0, :]
        F_mq = _extract_moment_quant_features(X_2d, self.quant_depth, self._numba_jobs)
        F_fft = _extract_spectral_features(X_2d, n_bands=self.n_fft_bands)
        return np.hstack([F_h, F_mq, F_fft])

    def _fit(self, X, y):
        self._validate_params()
        self._sklearn_jobs = check_n_jobs(self.n_jobs)
        self._numba_jobs = _check_numba_jobs(self._sklearn_jobs)

        if self.random_state is None:
            seed = None
        elif isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
        else:
            seed = int(
                check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
            )

        X_3d = self._preprocess(X)
        _, y_ind = np.unique(y, return_inverse=True)

        self._ridge_a = None
        self._tree_b = None
        self._mr = None
        self._scaler_a = None
        self._hydra = None

        if self.n_classes_ == 1:
            if self.mode in ("pure_b", "interval"):
                self.decision_ = "pure_b"
                self.w_a_ = 0.0
            else:
                self.decision_ = "pure_a"
                self.w_a_ = 1.0
            self.routing_info_ = {"decision": self.decision_, "w_a": self.w_a_}
            return self

        alphas = np.logspace(-3, 4, 15)

        if self.mode == "adaptive":
            F_a_all = self._fit_transform_a(X_3d, seed)
            F_b_all = self._fit_transform_b(X_3d, seed)

            tr_sub, val_sub = _safe_validation_split(
                y_ind, val_fraction=0.30, random_state=seed
            )
            if len(val_sub) > 0 and len(np.unique(y_ind[tr_sub])) >= 2:
                with _quiet_ridge_warnings():
                    r_val = RidgeClassifierCV(alphas=alphas).fit(
                        F_a_all[tr_sub], y_ind[tr_sub]
                    )
                val_a = float(
                    np.mean(r_val.predict(F_a_all[val_sub]) == y_ind[val_sub])
                )

                et_val = ExtraTreesClassifier(
                    n_estimators=min(50, self.n_estimators),
                    max_features=0.1,
                    criterion="entropy",
                    random_state=seed,
                    n_jobs=self._sklearn_jobs,
                ).fit(F_b_all[tr_sub], y_ind[tr_sub])
                val_b = float(
                    np.mean(et_val.predict(F_b_all[val_sub]) == y_ind[val_sub])
                )
            else:
                val_a, val_b = 0.5, 0.5

            diff = float(val_a - val_b)
            if diff > self.router_threshold:
                self.decision_ = "pure_a"
                self.w_a_ = 1.0
            elif diff < -self.router_threshold:
                self.decision_ = "pure_b"
                self.w_a_ = 0.0
            else:
                self.decision_ = "blend"
                self.w_a_ = float(np.clip(0.5 + 2.0 * diff, 0.15, 0.85))

            self.routing_info_ = {
                "val_A": val_a,
                "val_B": val_b,
                "diff": diff,
                "decision": self.decision_,
                "w_a": self.w_a_,
            }

            if self.decision_ == "pure_a":
                with _quiet_ridge_warnings():
                    self._ridge_a = RidgeClassifierCV(alphas=alphas).fit(F_a_all, y_ind)
                self._hydra = None
            elif self.decision_ == "pure_b":
                self._tree_b = ExtraTreesClassifier(
                    n_estimators=self.n_estimators,
                    max_features=0.1,
                    criterion="entropy",
                    random_state=seed,
                    n_jobs=self._sklearn_jobs,
                ).fit(F_b_all, y_ind)
                self._mr = None
                self._scaler_a = None
            else:
                with _quiet_ridge_warnings():
                    self._ridge_a = RidgeClassifierCV(alphas=alphas).fit(F_a_all, y_ind)
                self._tree_b = ExtraTreesClassifier(
                    n_estimators=self.n_estimators,
                    max_features=0.1,
                    criterion="entropy",
                    random_state=seed,
                    n_jobs=self._sklearn_jobs,
                ).fit(F_b_all, y_ind)

        elif self.mode in ("pure_a", "conv"):
            self.decision_ = "pure_a"
            self.w_a_ = 1.0
            self.routing_info_ = {"decision": "pure_a", "w_a": 1.0}
            F_a_all = self._fit_transform_a(X_3d, seed)
            with _quiet_ridge_warnings():
                self._ridge_a = RidgeClassifierCV(alphas=alphas).fit(F_a_all, y_ind)

        elif self.mode in ("pure_b", "interval"):
            self.decision_ = "pure_b"
            self.w_a_ = 0.0
            self.routing_info_ = {"decision": "pure_b", "w_a": 0.0}
            F_b_all = self._fit_transform_b(X_3d, seed)
            self._tree_b = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                max_features=0.1,
                criterion="entropy",
                random_state=seed,
                n_jobs=self._sklearn_jobs,
            ).fit(F_b_all, y_ind)

        else:  # fixed_blend
            self.decision_ = "blend"
            self.w_a_ = 0.50
            self.routing_info_ = {"decision": "blend", "w_a": 0.50}
            F_a_all = self._fit_transform_a(X_3d, seed)
            F_b_all = self._fit_transform_b(X_3d, seed)
            with _quiet_ridge_warnings():
                self._ridge_a = RidgeClassifierCV(alphas=alphas).fit(F_a_all, y_ind)
            self._tree_b = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                max_features=0.1,
                criterion="entropy",
                random_state=seed,
                n_jobs=self._sklearn_jobs,
            ).fit(F_b_all, y_ind)

        return self

    def _proba_a(self, X_3d):
        df = self._ridge_a.decision_function(self._transform_a(X_3d))
        if df.ndim == 1:
            df = np.column_stack([-df, df])
        return softmax(df, axis=1)

    def _proba_b(self, X_3d):
        return self._tree_b.predict_proba(self._transform_b(X_3d))

    def _predict_proba(self, X) -> np.ndarray:
        if self.n_classes_ == 1:
            return np.ones((len(X), 1), dtype=np.float64)

        X_3d = self._preprocess(X)
        if self.decision_ == "pure_a":
            return self._proba_a(X_3d)
        if self.decision_ == "pure_b":
            return self._proba_b(X_3d)
        return self.w_a_ * self._proba_a(X_3d) + (1.0 - self.w_a_) * self._proba_b(X_3d)

    def _predict(self, X) -> np.ndarray:
        if self.n_classes_ == 1:
            return np.repeat(self.classes_[0], len(X))

        X_3d = self._preprocess(X)
        if self.decision_ == "pure_a":
            preds_ind = self._ridge_a.predict(self._transform_a(X_3d))
            return self.classes_[preds_ind]
        if self.decision_ == "pure_b":
            preds_ind = self._tree_b.predict(self._transform_b(X_3d))
            return self.classes_[preds_ind]
        proba = self.w_a_ * self._proba_a(X_3d) + (1.0 - self.w_a_) * self._proba_b(
            X_3d
        )
        return self.classes_[np.argmax(proba, axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"``
            set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class.
        """
        return [
            {
                "n_kernels": 84,
                "hydra_groups": 2,
                "quant_depth": 2,
                "n_estimators": 10,
            },
            {
                "mode": "fixed_blend",
                "n_kernels": 84,
                "hydra_groups": 2,
                "quant_depth": 1,
                "n_estimators": 10,
            },
        ]
