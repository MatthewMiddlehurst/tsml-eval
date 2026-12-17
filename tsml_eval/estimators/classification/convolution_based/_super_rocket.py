"""SuperRocket transformation selection classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["SuperRocketClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import MultiRocket
from numba import get_num_threads, njit, prange, set_num_threads
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _check_numba_jobs,
    _quiet_ridge_warnings,
)


def _build_pruned_rep_schedule(
    n_features_per_dilation, biases, rep_selected_cols, rep_out_slots
):
    """Build compact active-bias arrays for one MultiRocket representation."""
    n_dilations = len(n_features_per_dilation)
    n_combs = 84 * n_dilations
    m_total = 84 * int(np.sum(n_features_per_dilation))

    if len(rep_selected_cols) == 0 or m_total == 0:
        return (
            np.zeros(n_combs + 1, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
        )

    out_slots = np.full((m_total, 4), -1, dtype=np.int32)
    pool_ops = rep_selected_cols // m_total
    bias_indices = rep_selected_cols % m_total
    out_slots[bias_indices, pool_ops] = rep_out_slots

    active_mask = np.any(out_slots >= 0, axis=1)
    kept_biases = np.ascontiguousarray(biases[active_mask], dtype=np.float32)
    kept_slots = np.ascontiguousarray(out_slots[active_mask], dtype=np.int32)

    # Each dilation d has 84 consecutive blocks of length n_features_per_dilation[d]
    comb_lengths = np.repeat(np.asarray(n_features_per_dilation, dtype=np.int32), 84)
    comb_raw_starts = np.zeros(n_combs + 1, dtype=np.int32)
    comb_raw_starts[1:] = np.cumsum(comb_lengths)

    active_cumsum = np.zeros(m_total + 1, dtype=np.int32)
    active_cumsum[1:] = np.cumsum(active_mask, dtype=np.int32)
    comb_starts = active_cumsum[comb_raw_starts]

    return comb_starts, kept_biases, kept_slots


@njit(fastmath=True, parallel=True, cache=True)
def _transform_rep_pruned_uni(
    X_rep,
    end_base,
    dilations,
    comb_starts,
    kept_biases,
    kept_slots,
    indices,
    out,
):
    """Evaluate only active MultiRocket univariate features for one representation."""
    n_cases, input_length = X_rep.shape
    n_dilations = len(dilations)
    n_kernels = len(indices)

    for example_index in prange(n_cases):
        _X = X_rep[example_index]
        A = -_X
        G = _X + _X + _X

        for dilation_index in range(n_dilations):
            d_comb_start = dilation_index * n_kernels
            if comb_starts[d_comb_start + n_kernels] == comb_starts[d_comb_start]:
                continue

            _padding0 = dilation_index % 2
            dilation = dilations[dilation_index]
            padding = ((9 - 1) * dilation) // 2

            C_alpha = np.zeros(input_length, dtype=np.float32)
            C_alpha[:] = A

            C_gamma = np.zeros((9, input_length), dtype=np.float32)
            C_gamma[9 // 2] = G

            start = dilation
            end = end_base - padding

            for gamma_index in range(9 // 2):
                C_alpha[-end:] = C_alpha[-end:] + A[:end]
                C_gamma[gamma_index, -end:] = G[:end]
                end += dilation

            for gamma_index in range(9 // 2 + 1, 9):
                C_alpha[:-start] = C_alpha[:-start] + A[start:]
                C_gamma[gamma_index, :-start] = G[start:]
                start += dilation

            for kernel_index in range(n_kernels):
                comb_idx = d_comb_start + kernel_index
                b_start = comb_starts[comb_idx]
                b_end = comb_starts[comb_idx + 1]
                if b_start == b_end:
                    continue

                _padding1 = (_padding0 + kernel_index) % 2
                index_0, index_1, index_2 = indices[kernel_index]
                C = C_alpha + C_gamma[index_0] + C_gamma[index_1] + C_gamma[index_2]

                if _padding1 == 0:
                    _c = C
                else:
                    _c = C[padding:-padding]

                c_len = _c.shape[0]
                for b_idx in range(b_start, b_end):
                    _bias = kept_biases[b_idx]

                    ppv = 0
                    last_val = 0
                    max_stretch = 0.0
                    mean_index = 0
                    mean = 0

                    for j in range(c_len):
                        if _c[j] > _bias:
                            ppv += 1
                            mean_index += j
                            mean += _c[j] + _bias
                        elif _c[j] < _bias:
                            stretch = j - last_val
                            if stretch > max_stretch:
                                max_stretch = stretch
                            last_val = j
                    stretch = c_len - 1 - last_val
                    if stretch > max_stretch:
                        max_stretch = stretch

                    s0 = kept_slots[b_idx, 0]
                    if s0 >= 0:
                        out[example_index, s0] = ppv / c_len
                    s1 = kept_slots[b_idx, 1]
                    if s1 >= 0:
                        out[example_index, s1] = max_stretch
                    s2 = kept_slots[b_idx, 2]
                    if s2 >= 0:
                        out[example_index, s2] = mean / ppv if ppv > 0 else 0
                    s3 = kept_slots[b_idx, 3]
                    if s3 >= 0:
                        out[example_index, s3] = mean_index / ppv if ppv > 0 else -1


@njit(fastmath=True, parallel=True, cache=True)
def _transform_rep_pruned_multi(
    X_rep,
    end_base,
    ch_starts,
    channel_indices,
    dilations,
    comb_starts,
    kept_biases,
    kept_slots,
    indices,
    out,
):
    """Evaluate only active MultiRocket multivariate features for one representation."""
    n_cases, n_channels, input_length = X_rep.shape
    n_dilations = len(dilations)
    n_kernels = len(indices)

    for example_index in prange(n_cases):
        _X = X_rep[example_index]
        A = -_X
        G = _X + _X + _X

        for dilation_index in range(n_dilations):
            d_comb_start = dilation_index * n_kernels
            if comb_starts[d_comb_start + n_kernels] == comb_starts[d_comb_start]:
                continue

            _padding0 = dilation_index % 2
            dilation = dilations[dilation_index]
            padding = ((9 - 1) * dilation) // 2

            C_alpha = np.zeros((n_channels, input_length), dtype=np.float32)
            C_alpha[:] = A

            C_gamma = np.zeros((9, n_channels, input_length), dtype=np.float32)
            C_gamma[9 // 2] = G

            start = dilation
            end = end_base - padding

            for gamma_index in range(9 // 2):
                C_alpha[:, -end:] = C_alpha[:, -end:] + A[:, :end]
                C_gamma[gamma_index, :, -end:] = G[:, :end]
                end += dilation

            for gamma_index in range(9 // 2 + 1, 9):
                C_alpha[:, :-start] = C_alpha[:, :-start] + A[:, start:]
                C_gamma[gamma_index, :, :-start] = G[:, start:]
                start += dilation

            for kernel_index in range(n_kernels):
                comb_idx = d_comb_start + kernel_index
                b_start = comb_starts[comb_idx]
                b_end = comb_starts[comb_idx + 1]
                if b_start == b_end:
                    continue

                channels_this_comb = channel_indices[
                    ch_starts[comb_idx] : ch_starts[comb_idx + 1]
                ]
                _padding1 = (_padding0 + kernel_index) % 2
                index_0, index_1, index_2 = indices[kernel_index]

                C = (
                    C_alpha[channels_this_comb]
                    + C_gamma[index_0][channels_this_comb]
                    + C_gamma[index_1][channels_this_comb]
                    + C_gamma[index_2][channels_this_comb]
                )
                C = np.sum(C, axis=0)

                if _padding1 == 0:
                    _c = C
                else:
                    _c = C[padding:-padding]

                c_len = _c.shape[0]
                for b_idx in range(b_start, b_end):
                    _bias = kept_biases[b_idx]

                    ppv = 0
                    last_val = 0
                    max_stretch = 0.0
                    mean_index = 0
                    mean = 0

                    for j in range(c_len):
                        if _c[j] > _bias:
                            ppv += 1
                            mean_index += j
                            mean += _c[j] + _bias
                        elif _c[j] < _bias:
                            stretch = j - last_val
                            if stretch > max_stretch:
                                max_stretch = stretch
                            last_val = j
                    stretch = c_len - 1 - last_val
                    if stretch > max_stretch:
                        max_stretch = stretch

                    s0 = kept_slots[b_idx, 0]
                    if s0 >= 0:
                        out[example_index, s0] = ppv / c_len
                    s1 = kept_slots[b_idx, 1]
                    if s1 >= 0:
                        out[example_index, s1] = max_stretch
                    s2 = kept_slots[b_idx, 2]
                    if s2 >= 0:
                        out[example_index, s2] = mean / ppv if ppv > 0 else 0
                    s3 = kept_slots[b_idx, 3]
                    if s3 >= 0:
                        out[example_index, s3] = mean_index / ppv if ppv > 0 else -1


def _split_train_val_indices(y_ind, n_classes, split_seed):
    """Build class-aligned disjoint 50/50 internal train and validation splits."""
    rng = check_random_state(split_seed)
    counts = np.bincount(y_ind, minlength=n_classes)
    if len(y_ind) < 2 * n_classes or int(counts.min()) < 2:
        idx = rng.permutation(len(y_ind))
        half = len(idx) // 2
        tr = idx[: len(idx) - half]
        val = idx[len(idx) - half :]
        if len(tr) > len(val):
            val = np.append(val, val[0])
        return tr, val

    tr_list = []
    val_list = []
    for c in range(n_classes):
        idx_c = np.flatnonzero(y_ind == c).copy()
        rng.shuffle(idx_c)
        half = len(idx_c) // 2
        tr_c = idx_c[: len(idx_c) - half]
        val_c = idx_c[len(idx_c) - half :]
        if len(tr_c) > len(val_c):
            val_c = np.append(val_c, val_c[0])
        tr_list.append(tr_c)
        val_list.append(val_c)
    return np.concatenate(tr_list), np.concatenate(val_list)


class SuperRocketClassifier(BaseClassifier):
    """SuperRocket transformation selection classifier.

    SuperRocket [1]_ generates a large candidate pool of ``H`` MultiRocket
    transformations (scalar ``{representation, convolution, pooling}`` features,
    ``400,000`` by default) and selects a subset of ``k`` transformations
    (``50,000`` by default) via differentiable DARTS-style bi-level optimisation:

    1. **Candidate extraction**: Fit ``MultiRocket`` with ``n_features // 8``
       kernels on the training series and extract all ``H`` candidate features.
    2. **Soft indication**: Parameterise a continuous indicating vector
       ``alpha = sigmoid(beta)`` in ``(0, 1)^H`` subject to a selectivity
       penalty ``sum_h (1 / beta_h)^2`` pushing ``alpha_h`` towards ``{0, 1}``
       and a cardinality penalty ``(sum_h alpha_h - k)^2``.
    3. **Bi-level optimisation**: Split the transformed training set 50/50 into
       internal training and validation subsets and jointly update a surrogate
       linear softmax classifier ``W`` on internal training minibatches (via
       ``n_inner_steps`` SGD steps) and ``beta`` on internal validation
       minibatches using the unrolled DARTS finite-difference Hessian-vector
       product approximation over ``n_epochs`` epochs.
    4. **Selection and ridge classification**: Retain the ``k`` features with
       the largest ``alpha`` values (or soft-weight all ``H`` features when
       ``soft_selection=True``), slice the cached training features directly,
       and fit a ``StandardScaler(with_mean=False)`` and ``RidgeClassifierCV``
       pipeline on all training instances. At test time, a pruned Numba
       transform evaluates only the active MultiRocket convolutions and biases
       required by the ``k`` selected features.

    Parameters
    ----------
    n_features : int, default=400000
        Target number of candidate MultiRocket features ``H`` (must be at least
        672). Passed to ``MultiRocket`` as ``n_kernels = n_features // 8``,
        producing ``672 * ((n_features // 8) // 84)`` candidate features
        (``399,840`` at ``n_features=400000``).
    k : int, default=50000
        Number of transformations ``K`` to select in Step 4 (clamped to the
        actual candidate count when ``k >= n_candidate_features_``).
    max_dilations_per_kernel : int, default=32
        Maximum number of dilations per MultiRocket kernel.
    n_epochs : int, default=10
        Number of bi-level optimisation epochs ``E`` in Step 3.
    batch_size : int, default=32
        Minibatch size ``B`` for internal training and validation updates.
    lr_weight : float, default=100.0
        Inner SGD learning rate ``eta_W`` for the surrogate linear classifier.
    lr_beta : float, default=0.01
        Outer SGD learning rate ``eta_beta`` for the indicating vector ``beta``.
    reg_lambda : float, default=0.01
        Regularisation weight ``lambda`` on ``L_{reg,1} + L_{reg,2}``.
    n_inner_steps : int, default=1
        Number of inner SGD updates of ``W`` per outer update (``1`` corresponds
        to the One-Step Update in Algorithm 1; values ``> 1`` implement the
        multi-step variant of Section 6.4.4 in [1]_).
    soft_selection : bool, default=False
        If False, hard-select the top-``k`` features in Step 4. If True,
        implement ``SuperRocket-Soft`` from Section 6.4.3 of [1]_ by fitting the
        final ridge classifier on ``alpha * Z`` across all candidate features.
    n_jobs : int, default=1
        The number of threads used for MultiRocket, Numba, and PyTorch CPU
        operations. ``-1`` means using all processors.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator controlling MultiRocket bias/channel
        sampling, the internal train/validation split, and PyTorch parameter
        initialisation and minibatch shuffling.

    Attributes
    ----------
    n_candidate_features_ : int
        Actual number of candidate MultiRocket features ``H`` generated.
    alpha_ : np.ndarray of shape (n_candidate_features_,)
        Learned indicating vector ``sigmoid(beta)`` after bi-level optimisation.
    selected_indices_ : np.ndarray of shape (n_selected_features_,)
        Sorted indices of the transformations retained for final classification.
    n_selected_features_ : int
        Number of features passed to the final ridge classifier.
    classifier_ : Pipeline or None
        Fitted ``StandardScaler(with_mean=False)`` and ``RidgeClassifierCV``
        pipeline (``None`` when ``n_classes_ == 1``).

    See Also
    --------
    SRocketClassifier, POCKETClassifier, DetachRocketClassifier

    Notes
    -----
    Requires ``torch>=2.0`` (a CPU build is sufficient; ``n_jobs`` controls
    both Numba and ``torch.set_num_threads``).

    The repository [2]_ contains an earlier research prototype that diverges
    from the published VLDB Journal specification [1]_ and has several defects;
    this implementation follows Algorithm 1 and Equations (6)–(19) of [1]_ with
    those issues resolved:

    1. **Candidate transform and test-time pruning**: While [1]_ specifies
       MultiRocket (raw series and first-order differences, supporting both
       univariate and multivariate inputs), ``SuperRocket.py`` in [2]_ invokes
       ``AnyRocket.py``, which computes raw-series convolutions only, rejects
       multivariate inputs, starts bias assignment at index ``1``
       (``feature_index_start = 1``), mutates the convolution vector
       ``C = C - _bias`` in-place across multiple biases of the same
       ``(dilation, kernel)``, and populates ``feature_para_dict`` only when
       ``example_index == 1``. Here candidate features are extracted with
       aeon's ``MultiRocket`` and pruned at inference time via Numba schedules
       that match ``MultiRocket.transform(X)[:, selected_indices_]`` exactly.
    2. **Bi-level objective and test-set isolation**: In ``SuperRocket.py``,
       ``weight_prime = W - lr_weight * grad_W`` is not written into the linear
       layer before validation gradients are computed (evaluating
       ``grad_Loss_val`` at ``W`` instead of ``W^{OSU}``), ``Mylayer.py``
       hardcodes ``10`` in place of ``lr_weight`` and ``reg_lambda`` while
       adding ``+10 / gamma^2`` directly to ``grad_alpha`` (wrong sign and
       variable relative to ``d(beta_h^-2) / d(beta_h) = -2 * beta_h^-3``), and
       the training loop either exits after one iteration when
       ``max_iteration=False`` (``1 > False``) or evaluates test-set accuracy
       every three iterations and retains the highest test score. Here features
       are standardised to zero mean and unit variance and normalised per
       instance to unit ``l_2`` norm before bi-level optimisation (matching the
       bounded feature-norm condition of Section 5.2 in [1]_ and preventing
       softmax logit saturation at ``lr_weight=100``), the surrogate linear
       layer is initialised at zero, ``beta`` is initialised to
       ``log(k / (H - k))`` so ``sum(alpha)`` starts at ``k`` without random
       ranking noise, ``1 / beta_h^2`` is damped as ``1 / (beta_h^2 + 0.25)`` to
       avoid division-by-zero spikes when ``beta_h`` crosses zero, the outer
       cross-entropy loss is scaled by ``k`` to match the ``O(H)`` regulariser
       scale under unit-norm inputs, and the DARTS finite-difference
       Hessian-vector product (Equation 18) is evaluated at ``W^{OSU}`` without
       touching test data. Column statistics and ``l_2`` norms are computed in
       row chunks directly from the candidate matrix to avoid extra ``(N, H)``
       allocations.
    3. **Internal validation split and short series**: ``get_data.py`` in [2]_
       skips classes with fewer than two instances and drops one instance from
       odd-sized classes in ``X_train_val``, while pairing internal train and
       validation minibatches by class index. Here a class-aligned disjoint
       50/50 split is used whenever every class has at least two training
       instances (falling back to an unstratified disjoint 50/50 split
       otherwise) and all minibatches are visited each epoch, all ``n_cases``
       training instances are used when fitting ``classifier_``, and series
       shorter than 10 time points are zero-padded to length 10.

    References
    ----------
    .. [1] Liang, Zhiyu, Chen Li, Xiongfei Li, Shourong Li, Zheng Liang,
       Chen Liang, Huaiyuan Liu, Shi Qiu, Jin Wang, and Hongzhi Wang.
       "Superrocket: efficient kernel-based transformation selection for fast
       and accurate time series classification." The VLDB Journal 35, no. 64
       (2026): 1-25.
    .. [2] https://github.com/researcher-797/SuperRocket

    Examples
    --------
    >>> from tsml_eval.estimators.classification.convolution_based import (
    ...     SuperRocketClassifier,
    ... )
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=20, n_channels=1, random_state=0)
    >>> clf = SuperRocketClassifier(
    ...     n_features=672, k=168, n_epochs=3, random_state=0
    ... )  # doctest: +SKIP
    >>> clf.fit(X, y)  # doctest: +SKIP
    SuperRocketClassifier(k=168, n_epochs=3, n_features=672, random_state=0)
    >>> y_pred = clf.predict(X)  # doctest: +SKIP
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "convolution",
        "python_dependencies": "torch>=2.0",
    }

    def __init__(
        self,
        n_features=400000,
        k=50000,
        max_dilations_per_kernel=32,
        n_epochs=10,
        batch_size=32,
        lr_weight=100.0,
        lr_beta=0.01,
        reg_lambda=0.01,
        n_inner_steps=1,
        soft_selection=False,
        n_jobs=1,
        random_state=None,
    ):
        self.n_features = n_features
        self.k = k
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr_weight = lr_weight
        self.lr_beta = lr_beta
        self.reg_lambda = reg_lambda
        self.n_inner_steps = n_inner_steps
        self.soft_selection = soft_selection
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _validate_hyperparameters(self):
        if self.n_features < 672:
            raise ValueError(f"n_features must be >= 672, got {self.n_features}.")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        if self.max_dilations_per_kernel < 1:
            raise ValueError(
                "max_dilations_per_kernel must be >= 1, got "
                f"{self.max_dilations_per_kernel}."
            )
        if self.n_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {self.n_epochs}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.lr_weight <= 0:
            raise ValueError(f"lr_weight must be > 0, got {self.lr_weight}.")
        if self.lr_beta <= 0:
            raise ValueError(f"lr_beta must be > 0, got {self.lr_beta}.")
        if self.reg_lambda < 0:
            raise ValueError(f"reg_lambda must be >= 0, got {self.reg_lambda}.")
        if self.n_inner_steps < 1:
            raise ValueError(f"n_inner_steps must be >= 1, got {self.n_inner_steps}.")

    @staticmethod
    def _preprocess_series(X):
        X_clean = np.nan_to_num(X, nan=0.0)
        if X_clean.shape[2] < 10:
            X_clean = np.pad(X_clean, ((0, 0), (0, 0), (0, 10 - X_clean.shape[2])))
        return X_clean

    def _learn_indicating_vector(
        self, Z_tr_raw, y_ind, target_k, split_seed, torch_seed
    ):
        import torch
        import torch.nn.functional as F

        N, H = Z_tr_raw.shape
        n_classes = self.n_classes_

        # Compute column mean/std and per-instance L2 norm in row chunks to
        # avoid extra (N, H) buffers during 400K-feature runs (Section 5.2).
        chunk_size = max(1, min(N, 64))
        sum_col = np.zeros(H, dtype=np.float64)
        for start in range(0, N, chunk_size):
            sum_col += Z_tr_raw[start : start + chunk_size].sum(
                axis=0, dtype=np.float64
            )
        mean = (sum_col / N).astype(np.float32)

        sq_diff = np.zeros(H, dtype=np.float64)
        for start in range(0, N, chunk_size):
            diff = Z_tr_raw[start : start + chunk_size] - mean
            sq_diff += np.einsum("ij,ij->j", diff, diff, dtype=np.float64)
        std = np.sqrt(sq_diff / N)
        safe_std = np.where(std > 0.0, std, 1.0)
        inv_std = np.where(std > 0.0, 1.0 / safe_std, 0.0).astype(np.float32)

        inv_row_norm = np.empty((N, 1), dtype=np.float32)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            normed = (Z_tr_raw[start:end] - mean) * inv_std
            rn = np.linalg.norm(normed, axis=1, keepdims=True)
            inv_row_norm[start:end] = (1.0 / np.maximum(rn, 1e-8)).astype(np.float32)

        idx_tr, idx_val = _split_train_val_indices(y_ind, n_classes, split_seed)

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(self._n_jobs)
        try:
            with torch.no_grad():
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(torch_seed))

                Z_raw_t = torch.from_numpy(Z_tr_raw)
                mean_t = torch.from_numpy(mean)
                inv_std_t = torch.from_numpy(inv_std)
                inv_rn_t = torch.from_numpy(inv_row_norm)

                idx_tr_t = torch.from_numpy(np.asarray(idx_tr, dtype=np.int64))
                idx_val_t = torch.from_numpy(np.asarray(idx_val, dtype=np.int64))
                yt = torch.from_numpy(y_ind[idx_tr]).long()
                yv = torch.from_numpy(y_ind[idx_val]).long()

                oh_all_t = F.one_hot(yt, num_classes=n_classes).to(torch.float32)
                oh_all_v = F.one_hot(yv, num_classes=n_classes).to(torch.float32)

                # Initialise beta uniformly to logit(k / H) so sum(alpha) == k at t=0
                p0 = min(max(target_k / H, 1e-4), 1.0 - 1e-4)
                b0 = float(np.log(p0 / (1.0 - p0)))
                beta = torch.full((H,), b0, dtype=torch.float32)

                W = torch.zeros((n_classes, H), dtype=torch.float32)
                b = torch.zeros(n_classes, dtype=torch.float32)

                lr_W = float(self.lr_weight)
                lr_beta = float(self.lr_beta)
                lam = float(self.reg_lambda)
                B = int(self.batch_size)
                n_inner = int(self.n_inner_steps)
                n_samples = len(idx_tr)
                inv_b = 1.0 / float(min(n_samples, B))
                cls_scale = float(target_k)

                for _ in range(int(self.n_epochs)):
                    perm = torch.randperm(n_samples, generator=gen)

                    for start in range(0, n_samples, B):
                        mb = perm[start : start + B]
                        rows_t = idx_tr_t[mb]
                        rows_v = idx_val_t[mb]

                        xt_b = ((Z_raw_t[rows_t] - mean_t) * inv_std_t) * inv_rn_t[
                            rows_t
                        ]
                        oh_t = oh_all_t[mb]
                        xv_b = ((Z_raw_t[rows_v] - mean_t) * inv_std_t) * inv_rn_t[
                            rows_v
                        ]
                        oh_v = oh_all_v[mb]

                        a = torch.sigmoid(beta)

                        # Inner SGD rollout on W (1 step = OSU in Eq. 16)
                        w_prev = W
                        b_prev = b
                        for _ in range(n_inner - 1):
                            gt_step = (
                                torch.softmax(xt_b @ (w_prev * a).T + b_prev, dim=1)
                                - oh_t
                            ) * inv_b
                            w_prev = w_prev - lr_W * ((gt_step.T @ xt_b) * a)
                            b_prev = b_prev - lr_W * gt_step.sum(dim=0)

                        gt = (
                            torch.softmax(xt_b @ (w_prev * a).T + b_prev, dim=1) - oh_t
                        ) * inv_b
                        mt = gt.T @ xt_b
                        w_osu = w_prev - lr_W * (mt * a)
                        b_osu = b_prev - lr_W * gt.sum(dim=0)

                        # Validation gradient at W^{OSU} (Eqs. 14, 18)
                        gv = (
                            torch.softmax(xv_b @ (w_osu * a).T + b_osu, dim=1) - oh_v
                        ) * inv_b
                        mv = gv.T @ xv_b
                        vw = mv * a
                        vb = gv.sum(dim=0)
                        d_alpha_cls = (w_osu * mv).sum(dim=0)

                        # DARTS finite-difference Hessian-vector product (Eq. 18)
                        v_norm = torch.sqrt(torch.sum(vw * vw) + torch.sum(vb * vb))
                        if float(v_norm) > 1e-12:
                            eps = 0.01 / v_norm
                            wp = w_prev + eps * vw
                            bp = b_prev + eps * vb
                            wm = w_prev - eps * vw
                            bm = b_prev - eps * vb

                            gp_mat = (
                                (torch.softmax(xt_b @ (wp * a).T + bp, dim=1) - oh_t)
                                * inv_b
                            ).T @ xt_b
                            gm_mat = (
                                (torch.softmax(xt_b @ (wm * a).T + bm, dim=1) - oh_t)
                                * inv_b
                            ).T @ xt_b
                            hvp_alpha = (
                                (wp * gp_mat).sum(dim=0) - (wm * gm_mat).sum(dim=0)
                            ) / (2.0 * eps)
                        else:
                            hvp_alpha = 0.0

                        d_total_alpha = cls_scale * (d_alpha_cls - lr_W * hvp_alpha)
                        if lam > 0.0:
                            d_total_alpha = d_total_alpha + 2.0 * lam * (
                                a.sum() - target_k
                            )

                        grad_beta = d_total_alpha * a * (1.0 - a)
                        if lam > 0.0:
                            denom = beta * beta + 0.25
                            grad_beta = grad_beta - (2.0 * lam * beta / (denom * denom))

                        beta = beta - lr_beta * grad_beta

                        # Update surrogate W with updated alpha (Alg. 1 Line 9)
                        a_new = torch.sigmoid(beta)
                        for _ in range(n_inner):
                            gt2 = (
                                torch.softmax(xt_b @ (W * a_new).T + b, dim=1) - oh_t
                            ) * inv_b
                            W = W - lr_W * ((gt2.T @ xt_b) * a_new)
                            b = b - lr_W * gt2.sum(dim=0)

                return torch.sigmoid(beta).numpy()
        finally:
            torch.set_num_threads(prev_threads)

    def _prepare_pruned_schedules(self):
        p0 = self._transformer.parameter
        p1 = self._transformer.parameter1
        if self._is_multivariate:
            n_ch_per_comb, ch_indices, dil0, nfpd0, biases0 = p0
            _, _, dil1, nfpd1, biases1 = p1
            ch_starts = np.zeros(len(n_ch_per_comb) + 1, dtype=np.int32)
            ch_starts[1:] = np.cumsum(n_ch_per_comb, dtype=np.int32)
            self._ch_starts = ch_starts
            self._ch_indices = np.ascontiguousarray(ch_indices, dtype=np.int32)
        else:
            dil0, nfpd0, biases0 = p0
            dil1, nfpd1, biases1 = p1
            self._ch_starts = None
            self._ch_indices = None

        self._dil0 = np.ascontiguousarray(dil0, dtype=np.int32)
        self._dil1 = np.ascontiguousarray(dil1, dtype=np.int32)

        m0_feat = 4 * 84 * int(np.sum(nfpd0))
        sel = self.selected_indices_
        slots = np.arange(len(sel), dtype=np.int32)

        mask0 = sel < m0_feat
        self._sched0 = _build_pruned_rep_schedule(
            nfpd0, biases0, sel[mask0], slots[mask0]
        )
        self._sched1 = _build_pruned_rep_schedule(
            nfpd1, biases1, sel[~mask0] - m0_feat, slots[~mask0]
        )

    def _transform_selected(self, X):
        X_clean = self._preprocess_series(X)
        if (
            self.soft_selection
            or self.n_selected_features_ == self.n_candidate_features_
        ):
            Xt = np.asarray(self._transformer.transform(X_clean), dtype=np.float32)
            if self.soft_selection:
                return Xt * self.alpha_
            return Xt

        n_cases, n_channels, n_timepoints = X_clean.shape
        X_f32 = X_clean.astype(np.float32, copy=False)
        out = np.zeros((n_cases, self.n_selected_features_), dtype=np.float32)
        indices = MultiRocket._indices

        prev_threads = get_num_threads()
        set_num_threads(self._n_jobs)
        try:
            cs0, kb0, ks0 = self._sched0
            cs1, kb1, ks1 = self._sched1
            if n_channels == 1:
                X_2d = X_f32.reshape(n_cases, n_timepoints)
                if len(kb0) > 0:
                    _transform_rep_pruned_uni(
                        X_2d, n_timepoints, self._dil0, cs0, kb0, ks0, indices, out
                    )
                if len(kb1) > 0:
                    X1_2d = np.diff(X_2d, 1)
                    _transform_rep_pruned_uni(
                        X1_2d, n_timepoints, self._dil1, cs1, kb1, ks1, indices, out
                    )
            else:
                if len(kb0) > 0:
                    _transform_rep_pruned_multi(
                        X_f32,
                        n_timepoints,
                        self._ch_starts,
                        self._ch_indices,
                        self._dil0,
                        cs0,
                        kb0,
                        ks0,
                        indices,
                        out,
                    )
                if len(kb1) > 0:
                    X1_3d = np.diff(X_f32, 1)
                    _transform_rep_pruned_multi(
                        X1_3d,
                        n_timepoints,
                        self._ch_starts,
                        self._ch_indices,
                        self._dil1,
                        cs1,
                        kb1,
                        ks1,
                        indices,
                        out,
                    )
        finally:
            set_num_threads(prev_threads)

        return np.nan_to_num(out)

    def _fit(self, X, y):
        self._validate_hyperparameters()
        self._n_jobs = _check_numba_jobs(self.n_jobs)

        if self.n_classes_ == 1:
            self.n_candidate_features_ = 1
            self.alpha_ = np.ones(1, dtype=np.float32)
            self.selected_indices_ = np.array([0], dtype=np.intp)
            self.n_selected_features_ = 1
            self.classifier_ = None
            return self

        rng = check_random_state(self.random_state)
        max_i32 = np.iinfo(np.int32).max
        if (
            isinstance(self.random_state, (int, np.integer))
            and 0 <= int(self.random_state) <= max_i32
        ):
            trf_seed = int(self.random_state)
        else:
            trf_seed = int(rng.randint(max_i32))
        split_seed = int(rng.randint(max_i32))
        torch_seed = int(rng.randint(max_i32))

        X_clean = self._preprocess_series(X)
        self._is_multivariate = X_clean.shape[1] > 1

        self._transformer = MultiRocket(
            n_kernels=int(self.n_features) // 8,
            max_dilations_per_kernel=int(self.max_dilations_per_kernel),
            n_features_per_kernel=4,
            n_jobs=self._n_jobs,
            random_state=trf_seed,
        ).fit(X_clean)
        Z_tr = np.asarray(self._transformer.transform(X_clean), dtype=np.float32)

        H = Z_tr.shape[1]
        self.n_candidate_features_ = H
        target_k = min(int(self.k), H)
        y_ind = np.array([self._class_dictionary[label] for label in y], dtype=int)

        if target_k == H and not self.soft_selection:
            self.alpha_ = np.ones(H, dtype=np.float32)
            self.selected_indices_ = np.arange(H, dtype=np.intp)
            self.n_selected_features_ = H
            Z_fit = Z_tr
            del Z_tr
        else:
            self.alpha_ = self._learn_indicating_vector(
                Z_tr, y_ind, target_k, split_seed, torch_seed
            )
            if self.soft_selection:
                self.selected_indices_ = np.arange(H, dtype=np.intp)
                self.n_selected_features_ = H
                Z_tr *= self.alpha_
                Z_fit = Z_tr
                del Z_tr
            else:
                topk_idx = np.argsort(-self.alpha_, kind="stable")[:target_k]
                self.selected_indices_ = np.sort(topk_idx).astype(np.intp)
                self.n_selected_features_ = target_k
                self._prepare_pruned_schedules()
                Z_fit = np.ascontiguousarray(
                    Z_tr[:, self.selected_indices_], dtype=np.float32
                )
                del Z_tr

        with _quiet_ridge_warnings():
            self.classifier_ = make_pipeline(
                StandardScaler(with_mean=False),
                RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)),
            ).fit(Z_fit, y_ind)

        return self

    def _predict(self, X):
        if self.n_classes_ == 1:
            return np.repeat(self.classes_[0], len(X))

        Xt = self._transform_selected(X)
        preds_ind = self.classifier_.predict(Xt)
        return self.classes_[preds_ind]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class.
        """
        return {
            "n_features": 672,
            "k": 168,
            "max_dilations_per_kernel": 4,
            "n_epochs": 3,
        }
