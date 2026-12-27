"""ManyROCKET adaptive multi-representation MiniRocket classifier."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["ManyRocketClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.transformations.collection.convolution_based import MiniRocket
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.fftpack import dct
from scipy.signal import hilbert
from sklearn.linear_model import RidgeClassifierCV
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._rocket_utils import (
    _check_numba_jobs,
    _quiet_ridge_warnings,
)

# Exact 62-tap Discrete Meyer ('dmey') FIR low-pass decomposition filter (PyWavelets)
_DMEY_DEC_LO = np.array(
    [
        0.0,
        -1.0099999569414229e-12,
        8.5194596367962140e-09,
        -1.1119449525952780e-08,
        -1.0798819539621958e-08,
        6.0669757413511352e-08,
        -1.0866516536735883e-07,
        8.2006806503864813e-08,
        1.1783004497663934e-07,
        -5.5063405652522782e-07,
        1.1307947017916706e-06,
        -1.4895492164971559e-06,
        7.3675728859037460e-07,
        3.2054419133447798e-06,
        -1.6312699734552807e-05,
        6.5543059305751491e-05,
        -6.0115023435160925e-04,
        -2.7046721246437250e-03,
        2.2025341009110021e-03,
        6.0458140973233040e-03,
        -6.3877183184971563e-03,
        -1.1061496392513451e-02,
        1.5270015130934803e-02,
        1.7423434103729693e-02,
        -3.2130793990211758e-02,
        -2.4348745906078023e-02,
        6.3739024322801596e-02,
        3.0655091960824263e-02,
        -1.3284520043622938e-01,
        -3.5087555656258346e-02,
        4.4459300275757724e-01,
        7.4458559231880628e-01,
        4.4459300275757724e-01,
        -3.5087555656258346e-02,
        -1.3284520043622938e-01,
        3.0655091960824263e-02,
        6.3739024322801596e-02,
        -2.4348745906078023e-02,
        -3.2130793990211758e-02,
        1.7423434103729693e-02,
        1.5270015130934803e-02,
        -1.1061496392513451e-02,
        -6.3877183184971563e-03,
        6.0458140973233040e-03,
        2.2025341009110021e-03,
        -2.7046721246437250e-03,
        -6.0115023435160925e-04,
        6.5543059305751491e-05,
        -1.6312699734552807e-05,
        3.2054419133447798e-06,
        7.3675728859037460e-07,
        -1.4895492164971559e-06,
        1.1307947017916706e-06,
        -5.5063405652522782e-07,
        1.1783004497663934e-07,
        8.2006806503864813e-08,
        -1.0866516536735883e-07,
        6.0669757413511352e-08,
        -1.0798819539621958e-08,
        -1.1119449525952780e-08,
        8.5194596367962140e-09,
        -1.0099999569414229e-12,
    ],
    dtype=np.float64,
)
_DMEY_DEC_LO_REV = np.ascontiguousarray(_DMEY_DEC_LO[::-1])

_VALID_TRANSFORMS = ("TIME", "DWT", "FFT", "DCT", "HLB", "DT1", "DT2")


def _fix_length_2d(X_2d, target_length):
    """Truncate or right-zero-pad 2D array ``(n_cases, L_in)`` to ``target_length``."""
    cur_len = X_2d.shape[1]
    if cur_len > target_length:
        return X_2d[:, :target_length]
    if cur_len < target_length:
        return np.pad(X_2d, ((0, 0), (0, target_length - cur_len)))
    return X_2d


def _dwt_dmey_approx_1level(X_2d):
    """Compute 1-level symmetric Discrete Meyer DWT approximation coefficients."""
    f_len = _DMEY_DEC_LO_REV.shape[0]
    length = X_2d.shape[1]
    xp = np.pad(X_2d, ((0, 0), (f_len - 1, f_len - 1)), mode="symmetric")
    n_out = (length + f_len - 1) // 2
    windows = sliding_window_view(xp, f_len, axis=1)
    return windows[:, 1 : 1 + 2 * n_out : 2, :] @ _DMEY_DEC_LO_REV


def _compute_representation(X_2d, name):
    """Transform ``(n_cases, L)`` float64 batch into ``(n_cases, 1, L)`` float32."""
    length = X_2d.shape[1]
    if name == "TIME":
        rep = X_2d
    elif name == "DT1":
        rep = np.diff(X_2d, n=1, axis=1)
    elif name == "DT2":
        rep = np.diff(X_2d, n=2, axis=1)
    elif name == "HLB":
        rep = np.abs(hilbert(X_2d, axis=1))
    elif name == "DWT":
        ca1 = _dwt_dmey_approx_1level(X_2d)
        ca2 = _dwt_dmey_approx_1level(ca1)
        rep = ca2
    elif name == "FFT":
        rep = np.abs(rfft(X_2d, axis=1))
    elif name == "DCT":
        rep = dct(X_2d, type=1, axis=1)
    else:
        raise ValueError(
            f"Unknown transform {name!r}. Expected one of {_VALID_TRANSFORMS}."
        )

    fixed = _fix_length_2d(rep, length)
    return np.ascontiguousarray(fixed[:, None, :], dtype=np.float32)


class ManyRocketClassifier(BaseClassifier):
    """ManyROCKET multi-representation MiniRocket classifier.

    ManyROCKET [1]_ projects each univariate time series into a subset of seven
    candidate time-, frequency-, time-frequency-, and derivative-domain
    representations, truncates or right-zero-pads every transformed series back
    to the input length ``L``, extracts ``MiniRocket`` PPV features independently
    from each representation, concatenates the resulting feature matrices, and
    fits a ``RidgeClassifierCV`` over ``np.logspace(-3, 3, 10)``.

    Supported representation identifiers (matching [2]_):

    - ``"TIME"``: raw time series;
    - ``"DWT"``: level-2 Discrete Meyer (``dmey``) wavelet approximation
      coefficients;
    - ``"DCT"``: Type-I discrete cosine transform;
    - ``"HLB"``: analytic signal amplitude envelope ``|hilbert(x)|``;
    - ``"DT1"``: first-order backward difference;
    - ``"DT2"``: second-order backward difference;
    - ``"FFT"``: one-sided real FFT magnitude spectrum ``|rfft(x)|``.

    The default ``transforms=("TIME", "DWT", "DCT", "HLB", "DT1")`` is the
    five-representation configuration selected and evaluated across 112 UCR
    datasets in [1]_ and [2]_.

    Parameters
    ----------
    transforms : sequence of str, default=("TIME", "DWT", "DCT", "HLB", "DT1")
        Non-empty sequence of representation names drawn from
        ``("TIME", "DWT", "FFT", "DCT", "HLB", "DT1", "DT2")`` (case-insensitive).
    n_kernels : int, default=10000
        Number of ``MiniRocket`` kernels fitted per active representation.
    max_dilations_per_kernel : int, default=32
        Maximum number of dilations per kernel in each ``MiniRocket`` transform.
    n_jobs : int, default=1
        The number of jobs to run in parallel for the ``MiniRocket`` transforms.
        ``-1`` means using all processors.
    random_state : int, RandomState instance or None, default=None
        Random seed or generator passed to each ``MiniRocket`` transform.

    Attributes
    ----------
    transforms_ : tuple of str
        Normalised uppercase tuple of active representation names.
    transformers_ : list of MiniRocket
        Fitted ``MiniRocket`` transformers, one per representation in
        ``transforms_``.
    classifier_ : RidgeClassifierCV or None
        Fitted ridge classifier over the concatenated representation features.

    Notes
    -----
    Following the reference implementation [2]_, ``DWT`` retains level-2
    symmetric Discrete Meyer (``dmey``) approximation coefficients, ``DCT`` uses
    SciPy's unnormalised Type-I transform, every transformed series is truncated
    or right-zero-padded to the input length ``L``, and ``RidgeClassifierCV`` is
    fitted directly on the concatenated ``[0, 1]`` PPV features without
    ``StandardScaler`` (Sections 4.1.2 and 5.9 of [1]_ give conflicting
    descriptions of feature scaling, while [2]_ and its published result files
    use unscaled ridge). Table 1 of [1]_ also evaluates ``n_kernels=2500`` and
    ``n_kernels=5000`` as faster accuracy-time operating points.

    References
    ----------
    .. [1] Kurnaz, Mehmet, and Celal Alagoz. "ManyROCKET: Adaptive parallel
       multi-representation MiniROCKET for time series classification." Journal
       of Computational Design and Engineering 13, no. 10 (2026): 126-142.
    .. [2] https://github.com/mehmet-kurnaz/ManyROCKET

    Examples
    --------
    >>> from tsml_eval.estimators.classification.convolution_based import (
    ...     ManyRocketClassifier,
    ... )
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=20, n_channels=1, random_state=0)
    >>> clf = ManyRocketClassifier(n_kernels=84, random_state=0)
    >>> clf.fit(X, y)
    ManyRocketClassifier(n_kernels=84, random_state=0)
    >>> y_pred = clf.predict(X)
    """

    _tags = {
        "capability:multithreading": True,
        "algorithm_type": "convolution",
    }

    def __init__(
        self,
        transforms=("TIME", "DWT", "DCT", "HLB", "DT1"),
        n_kernels=10000,
        max_dilations_per_kernel=32,
        n_jobs=1,
        random_state=None,
    ):
        self.transforms = transforms
        self.n_kernels = n_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _validate_params(self):
        if self.n_kernels < 84:
            raise ValueError(f"n_kernels must be >= 84, got {self.n_kernels}.")
        if self.max_dilations_per_kernel < 1:
            raise ValueError(
                "max_dilations_per_kernel must be >= 1, got "
                f"{self.max_dilations_per_kernel}."
            )
        if isinstance(self.transforms, str) or len(self.transforms) == 0:
            raise ValueError(
                "transforms must be a non-empty sequence of representation names."
            )
        norm = []
        for t in self.transforms:
            if not isinstance(t, str):
                raise ValueError(
                    f"Transform names must be strings, got {type(t).__name__}."
                )
            up = t.upper()
            if up not in _VALID_TRANSFORMS:
                raise ValueError(
                    f"Unknown transform {t!r}. Expected one of {_VALID_TRANSFORMS}."
                )
            norm.append(up)
        return tuple(norm)

    @staticmethod
    def _preprocess(X):
        X_2d = np.nan_to_num(X[:, 0, :].astype(np.float64, copy=False), nan=0.0)
        if X_2d.shape[1] < 9:
            X_2d = np.pad(X_2d, ((0, 0), (0, 9 - X_2d.shape[1])))
        return X_2d

    def _fit(self, X, y):
        self.transforms_ = self._validate_params()
        self._n_jobs = _check_numba_jobs(self.n_jobs)

        if self.random_state is None:
            seed = None
        elif isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
        else:
            seed = int(
                check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
            )

        X_2d = self._preprocess(X)
        _, y_ind = np.unique(y, return_inverse=True)

        self.transformers_ = []
        feature_blocks = []
        for name in self.transforms_:
            rep_3d = _compute_representation(X_2d, name)
            mr = MiniRocket(
                n_kernels=self.n_kernels,
                max_dilations_per_kernel=self.max_dilations_per_kernel,
                n_jobs=self._n_jobs,
                random_state=seed,
            )
            feature_blocks.append(mr.fit_transform(rep_3d))
            self.transformers_.append(mr)

        if self.n_classes_ == 1:
            self.classifier_ = None
            return self

        Z_train = np.hstack(feature_blocks)
        with _quiet_ridge_warnings():
            self.classifier_ = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(
                Z_train, y_ind
            )
        return self

    def _predict(self, X) -> np.ndarray:
        if self.n_classes_ == 1:
            return np.repeat(self.classes_[0], len(X))

        X_2d = self._preprocess(X)
        feature_blocks = [
            mr.transform(_compute_representation(X_2d, name))
            for name, mr in zip(self.transforms_, self.transformers_)
        ]
        Z_test = np.hstack(feature_blocks)
        preds_ind = self.classifier_.predict(Z_test)
        return self.classes_[preds_ind]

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
        return {"n_kernels": 84, "transforms": ("TIME", "DWT", "DCT")}
