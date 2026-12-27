"""Single-pass shared-convolution Multi-Head Arsenal classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["MultiHeadArsenalClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from numba import njit, prange
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._arsenal_utils import (
    KG6_IND1,
    KG6_IND2,
    KG6_IND3,
    KG6_IND4,
    KG6_IND5,
    _apply_prior_correction,
    _apply_series_scaler,
    _centre_logits,
    _channel_scale_anchors,
    _classifier_member_weight,
    _clean_3d_series,
    _combine_weighted_probas,
    _compute_channel_relevance_clf,
    _convolve_shift_6,
    _extract_view,
    _fit_dilations_generic,
    _fit_kg6_biases,
    _fit_level2_classifier_stacker,
    _fit_series_scaler,
    _KGSparseScaler,
    _make_fpe_poses,
    _numba_threads,
    _PrevalidatedRidgeClassifier,
    _probas_to_labels,
    _ProgressLogger,
    _project_slot_1d,
    _quantiles_golden,
    _resolve_numba_jobs,
    _sample_channel_slots,
    _update_competing_extrema,
)

_HEAD_FAMILIES = (
    "short_dilation_ppv_zcr",
    "long_dilation_ppv_zcr",
    "magnitude_stretch_mpv_lspv",
    "competing_group_counts",
    "coarse_fpe_temporal",
    "fine_fpe_temporal",
)
_VIEW_SPECS = (
    "raw_unnorm",
    "raw_znorm_diff1",
    "hilbert",
    "fft",
)


@njit(fastmath=True, cache=True)
def _pool_multihead_kernel(
    C,
    k_idx,
    f_start,
    n_feat_d,
    n_biases,
    f_split,
    biases,
    poses_coarse_pool,
    poses_fine_pool,
    C_max,
    C_min,
    C_max_idx,
    C_min_idx,
    r_h1,
    r_h2,
    r_h3,
    r_h5_pool,
    r_h6_pool,
):
    """Accumulate all 5 pooled head families from one length-6 kernel response."""
    _update_competing_extrema(C, k_idx, C_max, C_min, C_max_idx, C_min_idx)
    c_len = C.shape[0]
    n_long = n_biases - f_split

    for fc in range(n_feat_d):
        f_idx = f_start + fc
        bias = biases[f_idx]
        ppv = 0
        ppv_coarse = np.float32(0.0)
        ppv_fine = np.float32(0.0)
        last_val = 0
        max_stretch = 0.0
        mean = 0.0
        zero_count = 0

        for j in range(c_len):
            val = C[j]
            if j < c_len - 1:
                nxt = C[j + 1]
                if (val > bias and nxt < bias) or (val < bias and nxt > bias):
                    zero_count += 1
            if val > bias:
                ppv += 1
                mean += val + bias
                ppv_coarse += poses_coarse_pool[f_idx, j]
                ppv_fine += poses_fine_pool[f_idx, j]
            elif val < bias:
                stretch = j - last_val
                if stretch > max_stretch:
                    max_stretch = stretch
                last_val = j
        stretch = c_len - 1 - last_val
        if stretch > max_stretch:
            max_stretch = stretch

        ppv_rate = ppv / c_len
        zcr_rate = zero_count / c_len
        if f_idx < f_split:
            r_h1[f_idx] = ppv_rate
            r_h1[f_split + f_idx] = zcr_rate
        else:
            idx_l = f_idx - f_split
            r_h2[idx_l] = ppv_rate
            r_h2[n_long + idx_l] = zcr_rate

        r_h3[f_idx] = mean / ppv if ppv > 0 else 0.0
        r_h3[n_biases + f_idx] = max_stretch
        r_h5_pool[f_idx] = ppv_coarse / c_len
        r_h6_pool[f_idx] = ppv_fine / c_len


@njit(fastmath=True, parallel=True, cache=True)
def _multihead_kg6_sweep(
    X,
    dilations,
    n_features_per_dilation,
    biases,
    f_split,
    slot_n_ch,
    slot_ch_idx,
    slot_ch_weights,
    poses_coarse_pool,
    poses_coarse_hydra,
    poses_fine_pool,
    poses_fine_hydra,
    ind1,
    ind2,
    ind3,
    ind4,
    ind5,
):
    """Single-pass length-6 shift-add sweep producing 6 decoupled head blocks."""
    n_cases, _, raw_len = X.shape
    n_kernels = 62
    n_dilations = len(dilations)
    n_biases = n_kernels * np.sum(n_features_per_dilation)
    n_long = n_biases - f_split
    n_hydra = 2 * n_kernels * n_dilations

    h1_short = np.zeros((n_cases, 2 * f_split), dtype=np.float32)
    h2_long = np.zeros((n_cases, 2 * n_long), dtype=np.float32)
    h3_mag = np.zeros((n_cases, 2 * n_biases), dtype=np.float32)
    h4_comp = np.zeros((n_cases, n_hydra), dtype=np.float32)
    h5_pool = np.zeros((n_cases, n_biases), dtype=np.float32)
    h5_comp = np.zeros((n_cases, n_hydra), dtype=np.float32)
    h6_pool = np.zeros((n_cases, n_biases), dtype=np.float32)
    h6_comp = np.zeros((n_cases, n_hydra), dtype=np.float32)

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
                _pool_multihead_kernel(
                    C,
                    k,
                    f_start,
                    n_feat_d,
                    n_biases,
                    f_split,
                    biases,
                    poses_coarse_pool,
                    poses_fine_pool,
                    C_max_1,
                    C_min_1,
                    C_max_idx_1,
                    C_min_idx_1,
                    h1_short[c],
                    h2_long[c],
                    h3_mag[c],
                    h5_pool[c],
                    h6_pool[c],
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
                _pool_multihead_kernel(
                    C,
                    k,
                    f_start,
                    n_feat_d,
                    n_biases,
                    f_split,
                    biases,
                    poses_coarse_pool,
                    poses_fine_pool,
                    C_max_2,
                    C_min_2,
                    C_max_idx_2,
                    C_min_idx_2,
                    h1_short[c],
                    h2_long[c],
                    h3_mag[c],
                    h5_pool[c],
                    h6_pool[c],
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
                _pool_multihead_kernel(
                    C,
                    k,
                    f_start,
                    n_feat_d,
                    n_biases,
                    f_split,
                    biases,
                    poses_coarse_pool,
                    poses_fine_pool,
                    C_max_3,
                    C_min_3,
                    C_max_idx_3,
                    C_min_idx_3,
                    h1_short[c],
                    h2_long[c],
                    h3_mag[c],
                    h5_pool[c],
                    h6_pool[c],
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
                _pool_multihead_kernel(
                    C,
                    k,
                    f_start,
                    n_feat_d,
                    n_biases,
                    f_split,
                    biases,
                    poses_coarse_pool,
                    poses_fine_pool,
                    C_max_4,
                    C_min_4,
                    C_max_idx_4,
                    C_min_idx_4,
                    h1_short[c],
                    h2_long[c],
                    h3_mag[c],
                    h5_pool[c],
                    h6_pool[c],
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
                _pool_multihead_kernel(
                    C,
                    k,
                    f_start,
                    n_feat_d,
                    n_biases,
                    f_split,
                    biases,
                    poses_coarse_pool,
                    poses_fine_pool,
                    C_max_5,
                    C_min_5,
                    C_max_idx_5,
                    C_min_idx_5,
                    h1_short[c],
                    h2_long[c],
                    h3_mag[c],
                    h5_pool[c],
                    h6_pool[c],
                )
                f_start += n_feat_d

            max_base = h_idx
            min_base = h_idx + n_kernels
            for t in range(padded_len):
                # Group 1
                km1 = max_base + C_max_idx_1[t]
                kn1 = min_base + C_min_idx_1[t]
                v1 = np.float32(C_max_1[t])
                h4_comp[c, km1] += v1
                h4_comp[c, kn1] += 1.0
                h5_comp[c, km1] += v1 * poses_coarse_hydra[km1, t]
                h5_comp[c, kn1] += poses_coarse_hydra[kn1, t]
                h6_comp[c, km1] += v1 * poses_fine_hydra[km1, t]
                h6_comp[c, kn1] += poses_fine_hydra[kn1, t]

                # Group 2
                km2 = max_base + 6 + C_max_idx_2[t]
                kn2 = min_base + 6 + C_min_idx_2[t]
                v2 = np.float32(C_max_2[t])
                h4_comp[c, km2] += v2
                h4_comp[c, kn2] += 1.0
                h5_comp[c, km2] += v2 * poses_coarse_hydra[km2, t]
                h5_comp[c, kn2] += poses_coarse_hydra[kn2, t]
                h6_comp[c, km2] += v2 * poses_fine_hydra[km2, t]
                h6_comp[c, kn2] += poses_fine_hydra[kn2, t]

                # Group 3
                km3 = max_base + 21 + C_max_idx_3[t]
                kn3 = min_base + 21 + C_min_idx_3[t]
                v3 = np.float32(C_max_3[t])
                h4_comp[c, km3] += v3
                h4_comp[c, kn3] += 1.0
                h5_comp[c, km3] += v3 * poses_coarse_hydra[km3, t]
                h5_comp[c, kn3] += poses_coarse_hydra[kn3, t]
                h6_comp[c, km3] += v3 * poses_fine_hydra[km3, t]
                h6_comp[c, kn3] += poses_fine_hydra[kn3, t]

                # Group 4
                km4 = max_base + 41 + C_max_idx_4[t]
                kn4 = min_base + 41 + C_min_idx_4[t]
                v4 = np.float32(C_max_4[t])
                h4_comp[c, km4] += v4
                h4_comp[c, kn4] += 1.0
                h5_comp[c, km4] += v4 * poses_coarse_hydra[km4, t]
                h5_comp[c, kn4] += poses_coarse_hydra[kn4, t]
                h6_comp[c, km4] += v4 * poses_fine_hydra[km4, t]
                h6_comp[c, kn4] += poses_fine_hydra[kn4, t]

                # Group 5
                km5 = max_base + 56 + C_max_idx_5[t]
                kn5 = min_base + 56 + C_min_idx_5[t]
                v5 = np.float32(C_max_5[t])
                h4_comp[c, km5] += v5
                h4_comp[c, kn5] += 1.0
                h5_comp[c, km5] += v5 * poses_coarse_hydra[km5, t]
                h5_comp[c, kn5] += poses_coarse_hydra[kn5, t]
                h6_comp[c, km5] += v5 * poses_fine_hydra[km5, t]
                h6_comp[c, kn5] += poses_fine_hydra[kn5, t]

            h_idx += 2 * n_kernels

    return h1_short, h2_long, h3_mag, h4_comp, h5_pool, h5_comp, h6_pool, h6_comp


class _SingleSweepUnit:
    """One length-6 single-pass 6-head convolutional sweep on a single 3D signal."""

    def __init__(self, view_name, n_biases_budget, relevance=None, diff_pair_prob=0.15):
        self.view_name = view_name
        self.n_biases_budget = max(124, int(n_biases_budget))
        self.relevance = relevance
        self.diff_pair_prob = diff_pair_prob

    def fit_transform(self, Xs, rng, n_jobs):
        """Fit biases and sparse scalers on ``Xs`` and return 6 raw head matrices."""
        Xv = _extract_view(Xs, self.view_name, min_length=6)
        n_channels, series_len = Xv.shape[1], Xv.shape[2]

        self.dilations_, self.n_feat_per_dil_ = _fit_dilations_generic(
            series_len, self.n_biases_budget, 62, 6, max_dilations=32
        )
        n_dil = len(self.dilations_)
        n_biases = 62 * int(np.sum(self.n_feat_per_dil_))
        if n_dil >= 2:
            self.f_split_ = int(62 * np.sum(self.n_feat_per_dil_[: n_dil // 2]))
        else:
            self.f_split_ = max(1, n_biases // 2)

        n_slots = 5 * n_dil
        self.slot_n_ch_, self.slot_ch_idx_, self.slot_ch_w_ = _sample_channel_slots(
            n_slots,
            n_channels,
            rng,
            relevance=self.relevance,
            diff_pair_prob=self.diff_pair_prob if n_channels > 1 else 0.0,
        )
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

        max_pad = int(series_len + np.max(self.dilations_))
        n_hydra = 2 * 62 * n_dil
        s1, s2, s3, s4 = rng.randint(np.iinfo(np.int32).max, size=4)
        self.poses_coarse_pool_ = _make_fpe_poses(n_biases, max_pad, 1.5, int(s1))
        self.poses_coarse_hydra_ = _make_fpe_poses(n_hydra, max_pad, 1.5, int(s2))
        self.poses_fine_pool_ = _make_fpe_poses(n_biases, max_pad, 5.0, int(s3))
        self.poses_fine_hydra_ = _make_fpe_poses(n_hydra, max_pad, 5.0, int(s4))

        return self._run(Xv, n_jobs=n_jobs, fit_sparse=True)

    def transform(self, Xs, n_jobs):
        """Transform ``Xs`` into 6 head matrices using fitted sparse scalers."""
        Xv = _extract_view(Xs, self.view_name, min_length=6)
        return self._run(Xv, n_jobs=n_jobs, fit_sparse=False)

    def _run(self, Xv, n_jobs, fit_sparse):
        max_pad = int(Xv.shape[2] + np.max(self.dilations_))
        p_cp = self.poses_coarse_pool_
        p_ch = self.poses_coarse_hydra_
        p_fp = self.poses_fine_pool_
        p_fh = self.poses_fine_hydra_
        if max_pad > p_cp.shape[1]:
            pad_w = max_pad - p_cp.shape[1]
            p_cp = np.pad(p_cp, ((0, 0), (0, pad_w)), mode="edge")
            p_ch = np.pad(p_ch, ((0, 0), (0, pad_w)), mode="edge")
            p_fp = np.pad(p_fp, ((0, 0), (0, pad_w)), mode="edge")
            p_fh = np.pad(p_fh, ((0, 0), (0, pad_w)), mode="edge")

        with _numba_threads(n_jobs):
            h1, h2, h3, h4_c, h5_p, h5_c, h6_p, h6_c = _multihead_kg6_sweep(
                Xv,
                self.dilations_,
                self.n_feat_per_dil_,
                self.biases_,
                self.f_split_,
                self.slot_n_ch_,
                self.slot_ch_idx_,
                self.slot_ch_w_,
                p_cp,
                p_ch,
                p_fp,
                p_fh,
                KG6_IND1,
                KG6_IND2,
                KG6_IND3,
                KG6_IND4,
                KG6_IND5,
            )

        if fit_sparse:
            self.sp_raw_ = _KGSparseScaler(signed=False).fit(h4_c)
            self.sp_coarse_ = _KGSparseScaler(signed=True).fit(h5_c)
            self.sp_fine_ = _KGSparseScaler(signed=True).fit(h6_c)

        h4 = self.sp_raw_.transform(h4_c)
        h5 = np.hstack((h5_p, self.sp_coarse_.transform(h5_c)))
        h6 = np.hstack((h6_p, self.sp_fine_.transform(h6_c)))
        return [
            np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )
            for arr in (h1, h2, h3, h4, h5, h6)
        ]


class _MultiHeadViewExtractor:
    """Shared 6-head convolutional view extractor for one of the 4 MultiHead views."""

    def __init__(
        self,
        view_spec,
        n_biases_per_view=1240,
        is_regression=False,
        relevance=None,
    ):
        self.view_spec = view_spec
        self.n_biases_per_view = max(124, int(n_biases_per_view))
        self.is_regression = is_regression
        self.relevance = relevance

    def fit_transform(self, X_raw, rng, n_jobs):
        """Fit shared view sweep + 6 per-head scalers and return 6 matrices."""
        spec = self.view_spec
        rel = self.relevance if (X_raw.shape[1] > 1 and rng.rand() < 0.5) else None

        if spec == "raw_unnorm":
            self.series_scaler_ = _fit_series_scaler(X_raw, "none")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            self.units_ = [
                _SingleSweepUnit("raw", self.n_biases_per_view, relevance=rel)
            ]
            raw_heads = self.units_[0].fit_transform(Xs, rng, n_jobs)
            self.add_anchors_ = False

        elif spec == "raw_znorm_diff1":
            self.series_scaler_ = _fit_series_scaler(X_raw, "instance_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            half_b = max(124, self.n_biases_per_view // 2)
            u_raw = _SingleSweepUnit("raw", half_b, relevance=rel)
            u_diff = _SingleSweepUnit("diff1", half_b, relevance=rel)
            self.units_ = [u_raw, u_diff]
            rng1 = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            rng2 = np.random.RandomState(int(rng.randint(np.iinfo(np.int32).max)))
            h_raw = u_raw.fit_transform(Xs, rng1, n_jobs)
            h_diff = u_diff.fit_transform(Xs, rng2, n_jobs)
            raw_heads = [np.hstack((a, b)) for a, b in zip(h_raw, h_diff)]
            self.add_anchors_ = self.is_regression

        elif spec == "hilbert":
            self.series_scaler_ = _fit_series_scaler(X_raw, "dataset_channel_znorm")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            self.units_ = [
                _SingleSweepUnit("hilbert", self.n_biases_per_view, relevance=rel)
            ]
            raw_heads = self.units_[0].fit_transform(Xs, rng, n_jobs)
            self.add_anchors_ = self.is_regression

        elif spec == "fft":
            self.series_scaler_ = _fit_series_scaler(X_raw, "none")
            Xs = _apply_series_scaler(X_raw, self.series_scaler_)
            self.units_ = [
                _SingleSweepUnit("fft", self.n_biases_per_view, relevance=rel)
            ]
            raw_heads = self.units_[0].fit_transform(Xs, rng, n_jobs)
            self.add_anchors_ = False
        else:
            raise ValueError(f"Unknown view_spec: {spec!r}")

        anchors = _channel_scale_anchors(X_raw) if self.add_anchors_ else None
        self.head_scalers_ = []
        scaled_heads = []
        for mat in raw_heads:
            if anchors is not None:
                mat = np.hstack((mat, anchors))
            sc = StandardScaler(with_mean=True)
            scaled_heads.append(sc.fit_transform(mat).astype(np.float32, copy=False))
            self.head_scalers_.append(sc)
        return scaled_heads

    def transform(self, X_raw, n_jobs):
        """Transform test ``X_raw`` into 6 scaled head matrices."""
        Xs = _apply_series_scaler(X_raw, self.series_scaler_)
        if len(self.units_) == 1:
            raw_heads = self.units_[0].transform(Xs, n_jobs)
        else:
            h_raw = self.units_[0].transform(Xs, n_jobs)
            h_diff = self.units_[1].transform(Xs, n_jobs)
            raw_heads = [np.hstack((a, b)) for a, b in zip(h_raw, h_diff)]

        anchors = _channel_scale_anchors(X_raw) if self.add_anchors_ else None
        scaled_heads = []
        for mat, sc in zip(raw_heads, self.head_scalers_):
            if anchors is not None:
                mat = np.hstack((mat, anchors))
            scaled_heads.append(sc.transform(mat).astype(np.float32, copy=False))
        return scaled_heads


class MultiHeadArsenalClassifier(BaseClassifier):
    """Single-pass shared-convolution Multi-Head Arsenal classifier.

    Executes ``n_passes`` shared length-6 shift-add + competing-group sweeps
    across 4 representations (``Raw [unnorm]``, ``Raw [z-norm] + Diff1``,
    ``Hilbert``, ``FFT``) and partitions each sweep's features into 6 decoupled
    scale/pooling/temporal heads (``24`` heads per pass), giving each head its
    own regularisation ``lambda_m``, calibration scale ``c_m``, and LOO-skill
    weight ``w_m`` at ``1x`` convolution cost.

    Parameters
    ----------
    n_passes : int, default=1
        Number of seeded 4-view passes when ``time_limit_in_minutes <= 0``
        (``24`` heads per pass).
    n_biases_per_view : int, default=1240
        Number of kernel-dilation bias thresholds per view sweep.
    combiner : {"weighted", "stack"}, default="weighted"
        Ensemble combination mode: LOO-skill weighted average (``"weighted"``)
        or Level-2 ``_PrevalidatedRidgeClassifier`` stacker (``"stack"``).
    weight_power : float, default=4.0
        Exponent applied to head LOO skill/accuracy weights.
    weight_metric : {"nll_skill", "loocv_acc"}, default="nll_skill"
        Head weighting metric.
    prior_correction : float, default=0.0
        Non-negative exponent ``beta`` dividing combined probabilities by
        ``class_prior_ ** prior_correction`` before renormalising.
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
        weight_metric="nll_skill",
        prior_correction=0.0,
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
        self.weight_metric = weight_metric
        self.prior_correction = prior_correction
        self.time_limit_in_minutes = time_limit_in_minutes
        self.contract_max_passes = contract_max_passes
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
        if comb_mode not in ("weighted", "stack"):
            raise ValueError(
                f"Unknown combiner={self.combiner!r}. Choose 'weighted' or 'stack'."
            )
        if self.prior_correction < 0:
            raise ValueError(
                f"prior_correction must be non-negative, got {self.prior_correction}."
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

        _, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / counts.sum()
        y_ind = np.array([self._class_dictionary[label] for label in y], dtype=int)

        X_raw = _clean_3d_series(X, min_length=1)
        self.channel_relevance_ = _compute_channel_relevance_clf(
            X_raw, y_ind, self.n_classes_
        )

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
                    is_regression=False,
                    relevance=self.channel_relevance_,
                )
                head_mats = extractor.fit_transform(
                    X_raw, view_rng, n_jobs=self._numba_jobs
                )
                view_heads = []
                for fam_name, Xt_h in zip(_HEAD_FAMILIES, head_mats):
                    clf_h = _PrevalidatedRidgeClassifier().fit(Xt_h, y)
                    w = _classifier_member_weight(
                        clf_h,
                        y_ind,
                        weight_metric=self.weight_metric,
                        weight_power=float(self.weight_power),
                    )
                    view_heads.append(clf_h)
                    all_heads.append(clf_h)
                    self.weights_.append(w)
                    self.head_names_.append(f"p{passes_built}_{view_spec}_{fam_name}")
                del head_mats
                self.view_groups_.append((extractor, view_heads))
                logger.on_member(len(all_heads))

            passes_built += 1

        self.n_passes_ = passes_built
        self.n_estimators_ = len(all_heads)

        if comb_mode == "stack":
            self.meta_scaler_, self.meta_estimator_ = _fit_level2_classifier_stacker(
                all_heads, y, self.n_classes_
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
            [h.loocv_proba_ for h in all_heads],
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
            for extractor, view_heads in self.view_groups_:
                head_mats = extractor.transform(X_raw, n_jobs=self._numba_jobs)
                for clf_h, Xt_h in zip(view_heads, head_mats):
                    logit_blocks.append(_centre_logits(clf_h.decision_logits(Xt_h)))
                del head_mats
            meta_X = self.meta_scaler_.transform(np.hstack(logit_blocks)).astype(
                np.float32, copy=False
            )
            return _apply_prior_correction(
                self.meta_estimator_.predict_proba(meta_X),
                self.class_prior_,
                self.prior_correction,
            )

        probas_list = []
        for extractor, view_heads in self.view_groups_:
            head_mats = extractor.transform(X_raw, n_jobs=self._numba_jobs)
            for clf_h, Xt_h in zip(view_heads, head_mats):
                probas_list.append(clf_h.predict_proba(Xt_h))
            del head_mats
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
            return {"n_biases_per_view": 248, "n_passes": 1}
        if parameter_set == "contracting":
            return {
                "time_limit_in_minutes": 5,
                "n_biases_per_view": 124,
                "contract_max_passes": 1,
            }
        return {"n_biases_per_view": 124, "n_passes": 1}
