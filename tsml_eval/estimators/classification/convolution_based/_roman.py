"""ROMAN (ROuting Multiscale representAtioN) ROCKET classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["ROMANClassifier"]

import math

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import (
    MiniRocket,
    MultiRocket,
)
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _check_numba_jobs,
    _quiet_ridge_warnings,
)


def _mu_k(num_channels):
    """Return expected mixed channels per kernel under ROCKET channel sampling."""
    if num_channels <= 0:
        raise ValueError("num_channels must be >= 1.")
    m = min(int(num_channels), 9)
    return m - (math.lgamma(m + 1.0) / math.log(m + 1.0))


def _choose_s_roman(
    n_channels,
    alpha,
    length,
    min_timesteps_per_channel,
    s_exact=None,
    max_pseudochannels=None,
    n_channel_draws=None,
    min_coverage=None,
    s_max=None,
):
    """Select the ROMAN pyramid scale count ``S`` and per-scale window counts."""
    if n_channels <= 0:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}.")
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}.")
    if length <= 0:
        raise ValueError(f"length must be >= 1, got {length}.")
    if min_timesteps_per_channel <= 0:
        raise ValueError(
            "min_timesteps_per_channel must be >= 1, got "
            f"{min_timesteps_per_channel}."
        )
    if s_max is not None and s_max < 1:
        raise ValueError(f"s_max must be >= 1, got {s_max}.")

    using_exact = s_exact is not None
    using_budget = max_pseudochannels is not None
    using_coverage = (n_channel_draws is not None) or (min_coverage is not None)
    if sum([using_exact, using_budget, using_coverage]) != 1:
        raise ValueError(
            "Provide exactly one of S, max_pseudochannels, or the pair "
            "(n_channel_draws, min_coverage)."
        )

    if using_exact and s_exact < 1:
        raise ValueError(f"S must be >= 1, got {s_exact}.")
    if using_budget and max_pseudochannels < 1:
        raise ValueError(f"max_pseudochannels must be >= 1, got {max_pseudochannels}.")
    if using_coverage:
        if n_channel_draws is None or min_coverage is None:
            raise ValueError(
                "Coverage mode requires both n_channel_draws and min_coverage."
            )
        if n_channel_draws < 1:
            raise ValueError(f"n_channel_draws must be >= 1, got {n_channel_draws}.")
        if min_coverage <= 0:
            raise ValueError(f"min_coverage must be > 0, got {min_coverage}.")

    def _next_len(ls):
        if ls <= 1:
            return 1
        if (ls % 2) == 1:
            ls += 1
        return max(1, ls // 2)

    lengths = [int(length)]
    while lengths[-1] > 1:
        if s_max is not None and len(lengths) >= s_max:
            break
        lengths.append(_next_len(lengths[-1]))

    if length < min_timesteps_per_channel:
        return 1, [int(length)], [1], int(length)

    def _compute_windows(num_scales, l_base):
        windows = []
        for s in range(1, num_scales + 1):
            ls = lengths[s - 1]
            if ls <= l_base:
                windows.append(1)
            else:
                denom = (1.0 - alpha) * float(l_base)
                extra = int(math.ceil((ls - l_base) / max(1e-12, denom)))
                windows.append(1 + extra)
        return windows

    best_s = 1
    best_lengths = [int(length)]
    best_windows = [1]
    best_l_base = int(length)

    for s in range(1, len(lengths) + 1):
        l_base = lengths[s - 1]
        if l_base < min_timesteps_per_channel:
            break

        if using_exact:
            if s > s_exact:
                break
            ok = True
            cand_windows = _compute_windows(s, l_base)
        else:
            cand_windows = _compute_windows(s, l_base)
            c_prime = n_channels * int(sum(cand_windows))
            if using_budget:
                ok = c_prime <= max_pseudochannels
            else:
                expected_hits = n_channel_draws * _mu_k(c_prime) / float(c_prime)
                ok = expected_hits >= min_coverage

        if ok:
            best_s = s
            best_lengths = lengths[:s]
            best_windows = cand_windows
            best_l_base = l_base

    return best_s, best_lengths, best_windows, best_l_base


def _compute_window_bounds(length, n_windows, win_len):
    """Compute ``n_windows`` window ``[start, end)`` pairs of width ``win_len``."""
    if n_windows == 1 or length == win_len:
        return np.array([0], dtype=np.int32), np.array([win_len], dtype=np.int32)

    target_advance = length - win_len
    starts = np.empty(n_windows, dtype=np.int32)
    starts[0] = 0
    for w in range(1, n_windows):
        starts[w] = (w * target_advance) // (n_windows - 1)
    starts[-1] = length - win_len
    ends = starts + win_len
    starts = np.clip(starts, 0, length - win_len)
    ends = np.clip(ends, win_len, length)
    return starts, ends


class _RomanRoutingOperator:
    """Internal deterministic ROMAN routing operator matching ``gon-uri/ROMAN``."""

    def __init__(
        self,
        alpha=0.5,
        min_timesteps_per_channel=32,
        normalization=True,
        s_max=None,
        S=None,
        max_pseudochannels=None,
        n_channel_draws=None,
        min_coverage=None,
        eps=1e-8,
    ):
        self.alpha = alpha
        self.min_timesteps_per_channel = min_timesteps_per_channel
        self.normalization = normalization
        self.s_max = s_max
        self.S = S
        self.max_pseudochannels = max_pseudochannels
        self.n_channel_draws = n_channel_draws
        self.min_coverage = min_coverage
        self.eps = eps

    def fit(self, X):
        _, n_channels, length = X.shape
        s_out, lengths, windows, l_base = _choose_s_roman(
            n_channels=n_channels,
            alpha=self.alpha,
            length=length,
            min_timesteps_per_channel=self.min_timesteps_per_channel,
            s_exact=self.S,
            max_pseudochannels=self.max_pseudochannels,
            n_channel_draws=self.n_channel_draws,
            min_coverage=self.min_coverage,
            s_max=self.s_max,
        )

        starts = []
        ends = []
        for s in range(s_out):
            st, en = _compute_window_bounds(lengths[s], windows[s], l_base)
            starts.append(st)
            ends.append(en)

        if self.normalization:
            if np.isnan(X).all():
                mean = np.zeros(n_channels, dtype=np.float32)
                std = np.ones(n_channels, dtype=np.float32)
            else:
                mean = np.nanmean(X, axis=(0, 2))
                std = np.nanstd(X, axis=(0, 2), ddof=0)
                mean = np.nan_to_num(mean, nan=0.0).astype(np.float32)
                std = np.maximum(np.nan_to_num(std, nan=0.0), self.eps).astype(
                    np.float32
                )
            self.mean_x_ = mean
            self.std_x_ = std
        else:
            self.mean_x_ = None
            self.std_x_ = None

        self.S_ = int(s_out)
        self.L_ = int(length)
        self.C_ = int(n_channels)
        self.L_base_ = int(l_base)
        self.lengths_ = list(lengths)
        self.windows_ = list(windows)
        self.starts_ = starts
        self.ends_ = ends
        self.n_pseudochannels_ = int(n_channels * sum(windows))
        return self

    @staticmethod
    def _lowpass_and_decimate_by_2(X):
        length = X.shape[-1]
        if (length % 2) == 1:
            X = np.concatenate([X, X[..., -1:]], axis=-1)
            length += 1
        Xp = np.concatenate([X[:, :, 0:1], X, X[:, :, -1:]], axis=2)
        y = (
            Xp[:, :, 0:length]
            + 2.0 * Xp[:, :, 1 : length + 1]
            + Xp[:, :, 2 : length + 2]
        ) * 0.25
        return y[:, :, ::2]

    def transform(self, X, batch_size=1024):
        X3 = X.astype(np.float32, copy=False)
        n_cases, n_channels, _ = X3.shape

        if self.normalization:
            X3 = (X3 - self.mean_x_[None, :, None]) / self.std_x_[None, :, None]
            np.nan_to_num(X3, copy=False, nan=0.0)
        else:
            X3 = np.nan_to_num(X3, copy=True, nan=0.0)

        Z = np.empty((n_cases, self.n_pseudochannels_, self.L_base_), dtype=np.float32)

        for start in range(0, n_cases, batch_size):
            stop = start + batch_size
            pyr = [X3[start:stop]]
            for _ in range(2, self.S_ + 1):
                pyr.append(self._lowpass_and_decimate_by_2(pyr[-1]))

            out_idx = 0
            for s in range(self.S_):
                Xs = pyr[s]
                st = self.starts_[s]
                en = self.ends_[s]
                for w in range(st.shape[0]):
                    Z[start:stop, out_idx : out_idx + n_channels, :] = Xs[
                        :, :, int(st[w]) : int(en[w])
                    ]
                    out_idx += n_channels

        return Z

    def map_relevance(self, relevance):
        relevance = np.asarray(relevance)
        if relevance.ndim != 1 or len(relevance) != self.n_pseudochannels_:
            raise ValueError(
                f"Expected 1D relevance vector of length {self.n_pseudochannels_}, "
                f"got shape {relevance.shape}."
            )

        rel_c = np.zeros((self.C_, self.L_), dtype=np.float32)
        cnt_c = np.zeros((self.C_, self.L_), dtype=np.int32)
        rel_s = np.zeros((self.S_, self.L_), dtype=np.float32)
        cnt_s = np.zeros((self.S_, self.L_), dtype=np.int32)

        idx = 0
        for s in range(self.S_):
            stride = 2**s
            starts = self.starts_[s]
            ends = self.ends_[s]
            for w in range(self.windows_[s]):
                orig_start = max(0, min(self.L_, int(starts[w] * stride)))
                orig_end = max(0, min(self.L_, int(ends[w] * stride)))
                for c in range(self.C_):
                    rel_val = relevance[idx]
                    if orig_end > orig_start:
                        rel_norm = rel_val / float(stride)
                        rel_c[c, orig_start:orig_end] += rel_norm
                        cnt_c[c, orig_start:orig_end] += 1
                        rel_s[s, orig_start:orig_end] += rel_norm
                        cnt_s[s, orig_start:orig_end] += 1
                    idx += 1

        return rel_c / np.maximum(cnt_c, 1), rel_s / np.maximum(cnt_s, 1)


def _build_roman_validation_folds(y_ind, n_classes, seed, n_folds=4):
    """Build stratified validation blocks matching ``run_val_selection.py``."""
    if n_folds < 2:
        return None
    _, counts = np.unique(y_ind, return_counts=True)
    val_fraction = 1.0 / float(n_folds)
    n_val = int(np.floor(val_fraction * len(y_ind)))
    if int(counts.min()) < n_folds or n_val < n_classes:
        return None

    idx = np.arange(len(y_ind))
    try:
        rest, v1 = train_test_split(
            idx, test_size=val_fraction, stratify=y_ind, random_state=seed
        )
        folds = [(rest, v1)]
        if n_folds == 2:
            folds.append((v1, rest))
        else:
            skf = StratifiedKFold(n_splits=n_folds - 1, shuffle=True, random_state=seed)
            for _, take in skf.split(rest, y_ind[rest]):
                val = rest[take]
                fit = np.setdiff1d(idx, val, assume_unique=False)
                folds.append((fit, val))
    except ValueError:
        return None

    for _, val in folds:
        if len(np.unique(y_ind[val])) < n_classes:
            return None
    return folds


class ROMANClassifier(BaseClassifier):
    """ROMAN (ROuting Multiscale representAtioN) ROCKET classifier.

    ROMAN [1]_ is a deterministic multiscale routing front-end for convolutional
    time series classifiers. Given an input tensor of shape ``(n_cases, C, L)``,
    it constructs an anti-aliased dyadic pyramid of ``S`` scales using odd-length
    endpoint repetition, channelwise ``[1, 2, 1] / 4`` low-pass filtering with
    edge replication, and factor-2 decimation, yielding scale lengths
    ``L_s = ceil(L / 2**(s - 1))`` and common window width ``L_base = L_S``.
    At each scale ``s``, ``W_s = 1 + ceil((L_s - L_base) / ((1 - alpha) * L_base))``
    uniformly spaced overlapping windows of length ``L_base`` are extracted and
    stacked along the channel axis into ``C * sum_s W_s`` pseudochannels so
    coarse temporal position and multi-scale interactions become accessible
    through standard multivariate ROCKET channel mixing while shortening the
    convolved time axis.

    When ``S``, ``max_pseudochannels``, ``n_channel_draws``, and ``min_coverage``
    are all ``None``, ``S`` is selected from ``candidate_scales`` using the
    4-fold stratified training-set validation selector of Section 6.1 and
    Appendix H of [1]_ (preferring smaller ``S`` on ties and falling back to
    ``S=1`` when stratified class coverage is infeasible), before refitting on
    the full training set. Providing ``S``, ``max_pseudochannels``, or
    ``(n_channel_draws, min_coverage)`` applies that scale-selection rule
    directly without cross-validation [2]_, [3]_.

    Parameters
    ----------
    S : int or None, default=None
        Requested number of pyramid scales (``>= 1``), capped so
        ``L_base >= min_timesteps_per_channel``. If ``None`` (and neither budget
        nor coverage mode is configured), ``S`` is chosen via ``n_val_folds``
        stratified cross-validation over ``candidate_scales``.
    alpha : float, default=0.5
        Target window overlap fraction in ``[0, 1)``.
    min_timesteps_per_channel : int, default=32
        Minimum allowed coarsest-scale window length ``L_min``. Series shorter
        than ``min_timesteps_per_channel`` fall back to ``S_ = 1``.
    max_pseudochannels : int or None, default=None
        Pseudochannel budget mode: select the largest ``S`` satisfying
        ``C * sum_s W_s <= max_pseudochannels``. Mutually exclusive with ``S``
        and ``(n_channel_draws, min_coverage)``.
    n_channel_draws : int or None, default=None
        Downstream channel-subset draw count ``N`` for expected coverage mode.
        Must be supplied together with ``min_coverage``.
    min_coverage : float or None, default=None
        Minimum expected draws ``H`` covering each pseudochannel in coverage
        mode (``N * mu_k(C') / C' >= H``).
    s_max : int or None, default=None
        Optional hard upper bound on explored pyramid depth.
    candidate_scales : tuple of int, default=(1, 2, 3, 4)
        Candidate scale counts evaluated by internal cross-validation when
        automatic validation selection is active.
    n_val_folds : int, default=4
        Number of stratified validation folds used when selecting ``S`` over
        ``candidate_scales``.
    normalization : bool or "auto", default="auto"
        Dataset-level per-channel z-normalisation fitted on training inputs
        prior to pyramid construction. ``"auto"`` follows the recorded archive
        protocol of [1]_ and [3]_: ``rocket_transform="minirocket"`` bypasses
        ROMAN normalisation at ``S_ = 1`` and normalises for ``S_ >= 2``, whereas
        ``rocket_transform="multirocket"`` normalises for all ``S_ >= 1``.
    rocket_transform : {"minirocket", "multirocket"}, default="minirocket"
        Downstream ROCKET-family transform applied to the routed pseudochannels.
    n_kernels : int or None, default=None
        Number of kernels passed to the downstream ROCKET transform. If ``None``,
        uses ``10,000`` for ``"minirocket"`` and ``6,250`` for ``"multirocket"``
        as in [1]_.
    max_dilations_per_kernel : int, default=32
        Maximum number of dilations per kernel in the downstream ROCKET
        transform.
    n_jobs : int, default=1
        Number of parallel threads for the downstream ROCKET transform. ``-1``
        means using all processors.
    random_state : int, RandomState instance or None, default=None
        Random seed or generator controlling the internal validation split and
        downstream ROCKET transform.

    Attributes
    ----------
    S_ : int
        Realised number of pyramid scales in the fitted model.
    L_base_ : int
        Common temporal window length of the routed pseudochannels.
    lengths_ : list of int
        Realised sequence lengths ``L_1, ..., L_{S_}`` across scales.
    windows_ : list of int
        Number of extracted windows ``W_1, ..., W_{S_}`` per scale.
    n_pseudochannels_ : int
        Total number of routed pseudochannels ``C * sum_s W_s``.
    cv_scores_ : dict of {int: float} or None
        Mean validation accuracy per evaluated candidate scale when validation
        selection was used, or ``None`` otherwise.
    transformer_ : MiniRocket or MultiRocket
        Fitted downstream ROCKET transformer.
    classifier_ : RidgeClassifierCV or None
        Fitted ridge classifier over ``np.logspace(-3, 3, 10)``.

    See Also
    --------
    DetachRocketClassifier, DetachRocketEnsembleClassifier

    References
    ----------
    .. [1] Uribarri, Gonzalo. "ROMAN: A Multiscale Routing Operator for
       Convolutional Time Series Models." arXiv preprint arXiv:2604.02577 (2026).
    .. [2] https://github.com/gon-uri/ROMAN
    .. [3] https://github.com/gon-uri/ROMAN-paper

    Examples
    --------
    >>> from tsml_eval.estimators.classification.convolution_based import (
    ...     ROMANClassifier,
    ... )
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(
    ...     n_cases=20, n_channels=2, n_timepoints=64, random_state=0
    ... )
    >>> clf = ROMANClassifier(S=2, n_kernels=84, random_state=0)
    >>> clf.fit(X, y)
    ROMANClassifier(S=2, n_kernels=84, random_state=0)
    >>> y_pred = clf.predict(X)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "convolution",
    }

    def __init__(
        self,
        S=None,
        alpha=0.5,
        min_timesteps_per_channel=32,
        max_pseudochannels=None,
        n_channel_draws=None,
        min_coverage=None,
        s_max=None,
        candidate_scales=(1, 2, 3, 4),
        n_val_folds=4,
        normalization="auto",
        rocket_transform="minirocket",
        n_kernels=None,
        max_dilations_per_kernel=32,
        n_jobs=1,
        random_state=None,
    ):
        self.S = S
        self.alpha = alpha
        self.min_timesteps_per_channel = min_timesteps_per_channel
        self.max_pseudochannels = max_pseudochannels
        self.n_channel_draws = n_channel_draws
        self.min_coverage = min_coverage
        self.s_max = s_max
        self.candidate_scales = candidate_scales
        self.n_val_folds = n_val_folds
        self.normalization = normalization
        self.rocket_transform = rocket_transform
        self.n_kernels = n_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _validate_params(self):
        if not (0.0 <= self.alpha < 1.0):
            raise ValueError(f"alpha must be in [0, 1), got {self.alpha}.")
        if self.min_timesteps_per_channel < 1:
            raise ValueError(
                "min_timesteps_per_channel must be >= 1, got "
                f"{self.min_timesteps_per_channel}."
            )
        if self.s_max is not None and self.s_max < 1:
            raise ValueError(f"s_max must be >= 1, got {self.s_max}.")
        if self.normalization not in ("auto", True, False):
            raise ValueError(
                "normalization must be 'auto', True, or False, got "
                f"{self.normalization!r}."
            )
        if self.rocket_transform not in ("minirocket", "multirocket"):
            raise ValueError(
                "rocket_transform must be 'minirocket' or 'multirocket', got "
                f"{self.rocket_transform!r}."
            )
        if self.n_kernels is not None and self.n_kernels < 1:
            raise ValueError(f"n_kernels must be >= 1, got {self.n_kernels}.")
        if self.max_dilations_per_kernel < 1:
            raise ValueError(
                "max_dilations_per_kernel must be >= 1, got "
                f"{self.max_dilations_per_kernel}."
            )

        using_exact = self.S is not None
        using_budget = self.max_pseudochannels is not None
        using_coverage = (self.n_channel_draws is not None) or (
            self.min_coverage is not None
        )
        if sum([using_exact, using_budget, using_coverage]) > 1:
            raise ValueError(
                "Provide at most one of S, max_pseudochannels, or the pair "
                "(n_channel_draws, min_coverage)."
            )
        if using_exact and self.S < 1:
            raise ValueError(f"S must be >= 1, got {self.S}.")
        if using_budget and self.max_pseudochannels < 1:
            raise ValueError(
                "max_pseudochannels must be >= 1, got " f"{self.max_pseudochannels}."
            )
        if using_coverage:
            if self.n_channel_draws is None or self.min_coverage is None:
                raise ValueError(
                    "Coverage mode requires both n_channel_draws and min_coverage."
                )
            if self.n_channel_draws < 1:
                raise ValueError(
                    f"n_channel_draws must be >= 1, got {self.n_channel_draws}."
                )
            if self.min_coverage <= 0:
                raise ValueError(f"min_coverage must be > 0, got {self.min_coverage}.")
        if not (using_exact or using_budget or using_coverage):
            if len(self.candidate_scales) == 0 or any(
                s < 1 for s in self.candidate_scales
            ):
                raise ValueError(
                    "candidate_scales must be a non-empty sequence of integers "
                    f">= 1, got {self.candidate_scales!r}."
                )
            if self.n_val_folds < 2:
                raise ValueError(f"n_val_folds must be >= 2, got {self.n_val_folds}.")

    def _make_rocket(self, n_kernels, seed):
        if self.rocket_transform == "minirocket":
            return MiniRocket(
                n_kernels=n_kernels,
                max_dilations_per_kernel=self.max_dilations_per_kernel,
                n_jobs=self._n_jobs,
                random_state=seed,
            )
        return MultiRocket(
            n_kernels=n_kernels,
            max_dilations_per_kernel=self.max_dilations_per_kernel,
            n_jobs=self._n_jobs,
            random_state=seed,
        )

    def _resolve_normalization(self, effective_s):
        if self.normalization == "auto":
            if self.rocket_transform == "minirocket" and effective_s == 1:
                return False
            return True
        return bool(self.normalization)

    @staticmethod
    def _pad_for_rocket(Z):
        if Z.shape[2] < 9:
            return np.pad(Z, ((0, 0), (0, 0), (0, 9 - Z.shape[2])))
        return Z

    def _route_train_test(self, X_fit, X_eval, s_exact, use_bypass_s1):
        if use_bypass_s1:
            X_fit_clean = np.nan_to_num(X_fit, copy=True, nan=0.0)
            X_eval_clean = (
                None if X_eval is None else np.nan_to_num(X_eval, copy=True, nan=0.0)
            )
            return None, X_fit_clean, X_eval_clean

        norm_flag = True if self.normalization == "auto" else bool(self.normalization)
        op = _RomanRoutingOperator(
            alpha=self.alpha,
            min_timesteps_per_channel=self.min_timesteps_per_channel,
            normalization=norm_flag,
            s_max=self.s_max,
            S=s_exact,
            max_pseudochannels=self.max_pseudochannels if s_exact is None else None,
            n_channel_draws=self.n_channel_draws if s_exact is None else None,
            min_coverage=self.min_coverage if s_exact is None else None,
        ).fit(X_fit)

        if self.normalization == "auto" and not self._resolve_normalization(op.S_):
            op = _RomanRoutingOperator(
                alpha=self.alpha,
                min_timesteps_per_channel=self.min_timesteps_per_channel,
                normalization=False,
                s_max=self.s_max,
                S=op.S_,
            ).fit(X_fit)

        Z_fit = op.transform(X_fit)
        if self.rocket_transform == "multirocket":
            Z_fit = np.ascontiguousarray(Z_fit, dtype=np.float64)
        Z_eval = None
        if X_eval is not None:
            Z_eval = op.transform(X_eval)
            if self.rocket_transform == "multirocket":
                Z_eval = np.ascontiguousarray(Z_eval, dtype=np.float64)
        return op, Z_fit, Z_eval

    def _fit(self, X, y):
        self._validate_params()
        self._n_jobs = _check_numba_jobs(self.n_jobs)
        n_kernels = (
            (10000 if self.rocket_transform == "minirocket" else 6250)
            if self.n_kernels is None
            else int(self.n_kernels)
        )

        if self.random_state is None:
            seed = None
            val_seed = 0
        elif isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
            val_seed = seed
        else:
            rng = check_random_state(self.random_state)
            seed = int(rng.randint(np.iinfo(np.int32).max))
            val_seed = seed

        _, n_channels, length = X.shape
        _, y_ind = np.unique(y, return_inverse=True)

        auto_cv_mode = (
            self.S is None
            and self.max_pseudochannels is None
            and self.n_channel_draws is None
            and self.min_coverage is None
        )
        self.cv_scores_ = None
        selected_s = self.S

        if auto_cv_mode:
            unique_effective = []
            for s_cand in sorted({int(s) for s in self.candidate_scales}):
                s_eff, _, _, _ = _choose_s_roman(
                    n_channels=n_channels,
                    alpha=self.alpha,
                    length=length,
                    min_timesteps_per_channel=self.min_timesteps_per_channel,
                    s_exact=s_cand,
                    s_max=self.s_max,
                )
                if s_eff not in unique_effective:
                    unique_effective.append(s_eff)

            if len(unique_effective) <= 1 or self.n_classes_ < 2:
                selected_s = unique_effective[0] if unique_effective else 1
            else:
                folds = _build_roman_validation_folds(
                    y_ind, self.n_classes_, val_seed, n_folds=self.n_val_folds
                )
                if folds is None:
                    selected_s = 1
                else:
                    cv_scores = {}
                    for s_eff in unique_effective:
                        bypass_s1 = (
                            s_eff == 1
                            and self.rocket_transform == "minirocket"
                            and not self._resolve_normalization(1)
                        )
                        fold_accs = []
                        for fit_idx, val_idx in folds:
                            _, Z_fit, Z_val = self._route_train_test(
                                X[fit_idx], X[val_idx], s_eff, bypass_s1
                            )
                            tfm = self._make_rocket(n_kernels, seed)
                            F_fit = tfm.fit_transform(self._pad_for_rocket(Z_fit))
                            F_val = tfm.transform(self._pad_for_rocket(Z_val))
                            with _quiet_ridge_warnings():
                                clf_val = RidgeClassifierCV(
                                    alphas=np.logspace(-3, 3, 10)
                                ).fit(F_fit, y_ind[fit_idx])
                            fold_accs.append(
                                float(np.mean(clf_val.predict(F_val) == y_ind[val_idx]))
                            )
                        cv_scores[s_eff] = float(np.mean(fold_accs))

                    self.cv_scores_ = cv_scores
                    best_s = unique_effective[0]
                    best_acc = cv_scores[best_s]
                    for s_eff in unique_effective[1:]:
                        if cv_scores[s_eff] > best_acc:
                            best_acc = cv_scores[s_eff]
                            best_s = s_eff
                    selected_s = best_s

        # Fit final ROMAN operator on 100% of training set
        probe_op = _RomanRoutingOperator(
            alpha=self.alpha,
            min_timesteps_per_channel=self.min_timesteps_per_channel,
            normalization=False,
            s_max=self.s_max,
            S=selected_s,
            max_pseudochannels=(
                self.max_pseudochannels if selected_s is None else None
            ),
            n_channel_draws=(self.n_channel_draws if selected_s is None else None),
            min_coverage=self.min_coverage if selected_s is None else None,
        ).fit(X)

        norm_final = self._resolve_normalization(probe_op.S_)
        self._bypass_roman = (
            probe_op.S_ == 1
            and self.rocket_transform == "minirocket"
            and not norm_final
        )
        self._operator = _RomanRoutingOperator(
            alpha=self.alpha,
            min_timesteps_per_channel=self.min_timesteps_per_channel,
            normalization=norm_final,
            s_max=self.s_max,
            S=probe_op.S_,
        ).fit(X)

        self.S_ = self._operator.S_
        self.L_base_ = self._operator.L_base_
        self.lengths_ = self._operator.lengths_
        self.windows_ = self._operator.windows_
        self.n_pseudochannels_ = self._operator.n_pseudochannels_

        if self._bypass_roman:
            Z_train = np.nan_to_num(X, copy=True, nan=0.0)
        else:
            Z_train = self._operator.transform(X)
            if self.rocket_transform == "multirocket":
                Z_train = np.ascontiguousarray(Z_train, dtype=np.float64)

        self.transformer_ = self._make_rocket(n_kernels, seed)
        F_train = self.transformer_.fit_transform(self._pad_for_rocket(Z_train))

        if self.n_classes_ == 1:
            self.classifier_ = None
            return self

        with _quiet_ridge_warnings():
            self.classifier_ = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(
                F_train, y_ind
            )
        return self

    def _predict(self, X) -> np.ndarray:
        if self.n_classes_ == 1:
            return np.repeat(self.classes_[0], len(X))

        if self._bypass_roman:
            Z_test = np.nan_to_num(X, copy=True, nan=0.0)
        else:
            Z_test = self._operator.transform(X)
            if self.rocket_transform == "multirocket":
                Z_test = np.ascontiguousarray(Z_test, dtype=np.float64)

        F_test = self.transformer_.transform(self._pad_for_rocket(Z_test))
        preds_ind = self.classifier_.predict(F_test)
        return self.classes_[preds_ind]

    def map_relevance(self, relevance):
        """Project 1D pseudochannel relevance onto ``(C, L)`` and ``(S_, L)``."""
        self._check_is_fitted()
        return self._operator.map_relevance(relevance)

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
            {"n_kernels": 84, "candidate_scales": (1, 2)},
            {
                "S": 2,
                "min_timesteps_per_channel": 4,
                "n_kernels": 84,
                "rocket_transform": "multirocket",
            },
        ]
