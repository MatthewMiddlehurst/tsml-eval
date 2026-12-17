"""Federated ROCKET kernels and ridge classifier with kernel voting (Fed2RC+)."""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["Fed2RCPlusClassifier"]

import numpy as np
from aeon.classification import BaseClassifier
from aeon.utils.validation import check_n_jobs
from sklearn.linear_model import RidgeClassifierCV
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.convolution_based._federated_utils import (
    _federated_ridge,
    _normalise,
    _seeded_rocket_ppv,
    _SeededRocketFeatures,
    _split_clients,
)


class Fed2RCPlusClassifier(BaseClassifier):
    """Federated ROCKET kernels and ridge classifier with kernel voting (Fed2RC+).

    Fed2RC+ [1]_ extends Fed2RC (``Fed2RCClassifier``) with a multiclass kernel score
    and a single round of kernel selection. The training data is split between
    ``n_clients`` simulated clients. Each kernel is a single ROCKET kernel identified
    by its seed, and only its proportion of positive values (PPV) feature is used.

    Each client fits a ``RidgeClassifierCV`` on the PPV features of its own
    ``n_kernels`` kernels and sends the ``n_kernels // n_clients`` kernels with the
    highest scores to the server. For binary problems the score is the absolute
    weight. For multiclass problems each class's absolute weights are passed through
    a softmax, and the score is the mean over classes. The server takes the union of
    the selected kernels, which all clients then use, so the final model has
    ``n_kernels`` kernels when ``n_kernels`` is a multiple of ``n_clients``.

    The final ridge classifier is fitted in closed form from the sums of each
    client's ``X^T X`` and ``X^T Y``, with ``Y`` the one-hot class labels and no
    intercept, as in Fed2RC. Lambda is selected with the Fed2RC federated protocol:
    each client picks the lambda that fits its own data best when the model is
    fitted on the other clients' sums, and the server takes the mean of these
    weighted by each client's accuracy. Predictions are the argmax of the class
    scores, with the weights of each class scaled to unit norm.

    Parameters
    ----------
    n_kernels : int, default=10000
        Number of kernels each client starts with, and the number of kernels in the
        final model. [1]_ uses 100, 1000 and 10000.
    n_clients : int, default=4
        Number of simulated clients the training data is split between.
    n_jobs : int, default=1
        The number of jobs to run in parallel when applying kernels, and the number
        of clients to select the ridge lambda for in parallel. ``-1`` means using all
        processors.
    random_state : int, RandomState instance or None, default=None
        Seed or random number generator used to split the data between clients.

    Attributes
    ----------
    seeds_ : np.ndarray
        The seeds of the kernels in the final model.
    coef_ : np.ndarray
        The weights of the final model, of shape ``(len(seeds_), n_classes_)``.
    lambda_ : float
        The regularisation parameter selected for the final model.

    See Also
    --------
    Fed2RCClassifier, MiniFed2RCClassifier

    Notes
    -----
    This follows the fluke version of the reference Fed2RC+ code [2]_
    (``code/DAMI/fed2rc_with_voting_classifiers_fluke_version.py``), which stops
    after one round of kernel selection as described in [1]_, run with lambda
    selection and without compressing ``X^T X``. The script without fluke in the
    same folder does not run, and loops until the selected kernels stop changing as
    Fed2RC does. The split of the data between clients follows the scripts without
    fluke, as in ``Fed2RCClassifier``.

    [1]_ sums the softmax scores over classes, while the code takes their mean,
    which ranks the kernels the same way. Clients with only two of the classes
    use the binary score.

    Unlike Fed2RC, which usually ends with far fewer kernels than it starts with,
    the final model keeps ``n_kernels`` kernels, so the closed-form fit uses
    ``n_kernels`` by ``n_kernels`` matrices. Selecting lambda takes one
    eigendecomposition of such a matrix per client, which for 10000 kernels takes
    a few minutes each. ``n_jobs`` runs the clients in parallel.

    References
    ----------
    .. [1] Casella, Bruno, Samuele Fonio, Lorenzo Sciandra, Claudio Gallicchio, Marco
       Aldinucci, Mirko Polato, and Roberto Esposito. "Fast federated time series
       classification using rocket kernels and closed-form classifiers." Data
       Mining and Knowledge Discovery 40, 122 (2026).
    .. [2] https://github.com/CasellaJr/Fed2RC

    Examples
    --------
    >>> from tsml_eval.estimators.classification.convolution_based import (
    ...     Fed2RCPlusClassifier
    ... )
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X, y = make_example_3d_numpy(n_cases=20, random_state=0)
    >>> clf = Fed2RCPlusClassifier(n_kernels=40, random_state=0)
    >>> clf.fit(X, y)
    Fed2RCPlusClassifier(n_kernels=40, random_state=0)
    >>> y_pred = clf.predict(X)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "convolution",
    }

    def __init__(
        self,
        n_kernels=10000,
        n_clients=4,
        n_jobs=1,
        random_state=None,
    ):
        self.n_kernels = n_kernels
        self.n_clients = n_clients
        self.n_jobs = n_jobs
        self.random_state = random_state

        super().__init__()

    def _fit(self, X, y):
        if self.n_kernels < self.n_clients:
            raise ValueError("n_kernels must be at least n_clients.")

        self._n_jobs = check_n_jobs(self.n_jobs)
        rng = check_random_state(self.random_state)
        y = np.array([self._class_dictionary[label] for label in y])

        n_top = self.n_kernels // self.n_clients
        clients = _split_clients(X, y, self.n_clients, rng, reuse_small_classes=False)
        features = [_SeededRocketFeatures(X[idx], self._n_jobs) for idx in clients]

        selected_seeds = []
        for c, idx in enumerate(clients):
            seeds = np.arange(c * self.n_kernels, (c + 1) * self.n_kernels)
            ridge = RidgeClassifierCV(alphas=np.logspace(-3, 0, 100))
            ridge.fit(features[c].transform(seeds), y[idx])

            top = np.argsort(-_kernel_scores(ridge.coef_))[:n_top]
            selected_seeds.append(seeds[top])

        self.seeds_ = np.unique(np.concatenate(selected_seeds))
        self.coef_, self.lambda_ = _federated_ridge(
            [f.transform(self.seeds_) for f in features],
            [y[idx] for idx in clients],
            self.n_classes_,
            n_jobs=self._n_jobs,
        )

        return self

    def _predict(self, X):
        Xt = _seeded_rocket_ppv(_normalise(X), self.seeds_, self._n_jobs)
        return self.classes_[np.argmax(Xt @ self.coef_, axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class.
        """
        return {"n_kernels": 20}


def _kernel_scores(coef):
    """Score each kernel from a client's ridge weights, as in the Fed2RC+ code.

    Binary problems use the absolute weights. For multiclass problems, each class's
    absolute weights go through a softmax and the score is the mean over classes.
    The softmax divides by a sequential sum, as the reference code's built-in
    ``sum`` does, so the scores and the kernel order match it exactly.
    """
    coef = np.atleast_2d(coef)
    if coef.shape[0] == 1:
        return np.abs(coef[0])

    votes = np.zeros(coef.shape)
    for i, w in enumerate(np.abs(coef)):
        e = np.exp(w)
        votes[i] = e / np.cumsum(e)[-1]
    return np.mean(votes, axis=0)
