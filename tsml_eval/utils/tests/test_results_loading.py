"""Tests for the results loading utilities."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from tsml_eval.evaluation.storage import (
    ClassifierResults,
    ClustererResults,
    ForecasterResults,
    RegressorResults,
)
from tsml_eval.testing.testing_utils import _TEST_RESULTS_PATH
from tsml_eval.utils.experiments import _attributes_path, estimator_attributes_to_file
from tsml_eval.utils.results_loading import (
    _parse_parameter_info,
    estimator_results_to_array,
    estimator_results_to_dict,
    load_estimator_attributes,
    load_estimator_parameters,
    load_estimator_results,
    load_estimator_results_to_array,
    load_estimator_results_to_dict,
)


@pytest.mark.parametrize(
    "type,path",
    [
        (
            ClassifierResults,
            _TEST_RESULTS_PATH
            + "/classification/ROCKET/Predictions/MinimalChinatown/testResample0.csv",
        ),
        (
            ClustererResults,
            _TEST_RESULTS_PATH
            + "/clustering/KMeans/Predictions/MinimalChinatown/trainResample0.csv",
        ),
        (
            RegressorResults,
            _TEST_RESULTS_PATH
            + "/regression/ROCKET/Predictions/MinimalGasPrices/testResample0.csv",
        ),
        (
            ForecasterResults,
            _TEST_RESULTS_PATH
            + "/forecasting/NaiveForecaster/Predictions/ShampooSales/testResample0.csv",
        ),
    ],
)
def test_load_estimator_results(type, path):
    """Test loading arbitrary estimator results from a file."""
    er = load_estimator_results(path)
    assert isinstance(er, type)


def test_results_loading_import():
    """Test the module can be imported before tsml_eval.evaluation."""
    subprocess.run(
        [sys.executable, "-c", "import tsml_eval.utils.results_loading"], check=True
    )


def test_load_estimator_results_invalid():
    """Test loading invalid estimator results from a file."""
    with pytest.raises(ValueError, match="Unable to determine the type"):
        load_estimator_results(_TEST_RESULTS_PATH + "/broken/brokenResultsFile.csv")


classifiers = ["ROCKET", "TSF", "1NN-DTW"]
datasets = ["Chinatown", "ItalyPowerDemand", "Trace"]


def test_load_estimator_results_to_dict():
    """Test loading results returned in a dict."""
    res = load_estimator_results_to_dict(
        _TEST_RESULTS_PATH + "/classification/",
        classifiers,
        datasets,
        "accuracy",
        resamples=1,
    )
    assert isinstance(res, dict)
    assert len(res) == 3
    assert all(len(v) == 3 for v in res.values())
    assert res["ROCKET"]["Chinatown"] == 0.9795918367346939

    # test resamples
    res2 = load_estimator_results_to_dict(
        _TEST_RESULTS_PATH + "/classification/",
        classifiers,
        datasets,
        "accuracy",
        resamples=3,
    )
    assert isinstance(res2, dict)
    assert len(res2) == 3
    assert all(len(v) == 3 for v in res2.values())
    assert isinstance(res2["ROCKET"]["Chinatown"], np.ndarray)
    assert len(res2["ROCKET"]["Chinatown"]) == 3
    assert res2["ROCKET"]["Chinatown"][0] == 0.9795918367346939
    assert np.average(res2["ROCKET"]["Chinatown"]) == 0.9698736637512148


def test_load_estimator_results_to_array():
    """Test loading results returned in an array."""
    res, data_names, est_names = load_estimator_results_to_array(
        _TEST_RESULTS_PATH + "/classification/",
        classifiers,
        datasets,
        "accuracy",
        resamples=1,
    )
    assert isinstance(res, np.ndarray)
    assert res.shape == (3, 3)
    assert res[0][0] == 0.9795918367346939
    assert isinstance(data_names, list) and isinstance(est_names, list)
    assert data_names == datasets
    assert est_names == classifiers

    # test resamples
    res2, data_names2, est_names2 = load_estimator_results_to_array(
        _TEST_RESULTS_PATH + "/classification/",
        classifiers,
        datasets,
        "accuracy",
        resamples=3,
    )
    assert isinstance(res2, np.ndarray)
    assert res2.shape == (3, 3)
    assert res2[0][0] == 0.9698736637512148
    assert isinstance(data_names2, list) and isinstance(est_names2, list)
    assert data_names2 == datasets
    assert est_names2 == classifiers


def test_load_estimator_results_missing():
    """Test loading results with missing results."""
    paths = [
        _TEST_RESULTS_PATH
        + "/classification/ROCKET/Predictions/Chinatown/testResample0.csv",
        _TEST_RESULTS_PATH
        + "/classification/TSF/Predictions/Chinatown/testResample0.csv",
        _TEST_RESULTS_PATH
        + "/classification/ROCKET/Predictions/Trace/testResample0.csv",
        _TEST_RESULTS_PATH + "/classification/TSF/Predictions/Trace/testResample0.csv",
        _TEST_RESULTS_PATH
        + "/classification/ROCKET/Predictions/ItalyPowerDemand/testResample0.csv",
    ]
    res_objects = [load_estimator_results(p) for p in paths]

    res_dict = estimator_results_to_dict(
        res_objects,
        "accuracy",
    )
    assert isinstance(res_dict, dict)
    assert len(res_dict) == 2
    assert len(res_dict["ROCKET"]) == 3
    assert len(res_dict["TSF"]) == 2

    res_arr, data_names, est_names = estimator_results_to_array(
        res_objects,
        "accuracy",
        include_missing=True,
    )
    assert isinstance(res_arr, np.ndarray)
    assert res_arr.shape == (3, 2)
    assert np.isnan(res_arr).any()
    assert len(data_names) == 3
    assert len(est_names) == 2


def test_load_estimator_results_by_problem_missing():
    """Test loading results from file with missing results."""
    path = _TEST_RESULTS_PATH + "/classification/"
    est = ["ROCKET", "TSF", "STC"]
    data = ["Chinatown", "ArrowHead"]

    with pytest.raises(FileNotFoundError):
        load_estimator_results_to_dict(path, est, data, "accuracy", resamples=1)

    res_dict = load_estimator_results_to_dict(
        path, est, data, "accuracy", resamples=1, error_on_missing=False
    )
    assert list(res_dict.keys()) == est
    assert list(res_dict["ROCKET"].keys()) == ["Chinatown"]
    assert list(res_dict["STC"].keys()) == ["ArrowHead"]

    # ROCKET has three Chinatown resamples, an incomplete set counts as missing
    res_dict = load_estimator_results_to_dict(
        path, ["ROCKET"], ["Chinatown"], "accuracy", resamples=4, error_on_missing=False
    )
    assert res_dict == {"ROCKET": {}}

    res, data_names, est_names = load_estimator_results_to_array(
        path, est, data, "accuracy", resamples=1, error_on_missing=False
    )
    assert res.shape == (0,)
    assert data_names == []
    assert est_names == est

    res, data_names, est_names = load_estimator_results_to_array(
        path,
        est,
        data,
        "accuracy",
        resamples=1,
        error_on_missing=False,
        include_missing=True,
    )
    assert res.shape == (2, 3)
    assert res[0][0] == 0.9795918367346939
    assert np.isnan(res[0][2]) and np.isnan(res[1][0])
    assert data_names == data
    assert est_names == est


def test_load_estimator_results_to_array_dataset_file(tmp_path):
    """Test loading results to an array with dataset names from a file."""
    dataset_file = tmp_path / "datasets.txt"
    dataset_file.write_text("\n".join(datasets) + "\n")

    res, data_names, est_names = load_estimator_results_to_array(
        _TEST_RESULTS_PATH + "/classification/",
        classifiers,
        str(dataset_file),
        "accuracy",
        resamples=1,
    )
    assert res.shape == (3, 3)
    assert res[0][0] == 0.9795918367346939
    assert data_names == datasets
    assert est_names == classifiers


def test_load_estimator_parameters(tmp_path):
    """Test collating parameters from results files."""
    params = load_estimator_parameters(
        _TEST_RESULTS_PATH + "/classification/",
        "ROCKET",
        datasets,
        ["random_state", "num_kernels", "rocket_transform", "not_a_parameter"],
        resamples=3,
        save_path=str(tmp_path),
    )
    assert list(params.keys()) == [
        "random_state",
        "num_kernels",
        "rocket_transform",
        "not_a_parameter",
    ]
    for df in params.values():
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (3, 3)
        assert list(df.index) == datasets
        assert list(df.columns) == [0, 1, 2]

    assert (params["random_state"].to_numpy() == [[0, 1, 2]] * 3).all()
    assert (params["num_kernels"].to_numpy() == 10000).all()
    assert (params["rocket_transform"].to_numpy() == "rocket").all()
    assert params["not_a_parameter"].isna().all().all()

    saved = pd.read_csv(tmp_path / "random_state.csv", index_col=0)
    assert list(saved.index) == datasets
    assert (saved.to_numpy() == [[0, 1, 2]] * 3).all()


def test_load_estimator_parameters_missing():
    """Test collating parameters with missing results files."""
    with pytest.raises(FileNotFoundError):
        load_estimator_parameters(
            _TEST_RESULTS_PATH + "/classification/",
            "ROCKET",
            ["Chinatown", "ArrowHead"],
            "random_state",
        )

    params = load_estimator_parameters(
        _TEST_RESULTS_PATH + "/classification/",
        "ROCKET",
        ["Chinatown", "ArrowHead"],
        "random_state",
        error_on_missing=False,
    )
    assert params["random_state"].loc["Chinatown", 0] == 0
    assert np.isnan(params["random_state"].loc["ArrowHead", 0])


def test_parse_parameter_info():
    """Test splitting a written parameter dictionary."""
    params = _parse_parameter_info(
        "{'a': inf, 'b': None, 'estimator': RocketClassifier(n_kernels=5, x='a,b'), "
        "'l': [1, (2, 3)], 'f': np.float64(0.5), 'd': {'x': 1, 'y': 'z'}, "
        '"s": "it\'s", \'n\': -2}'
    )
    assert params == {
        "a": np.inf,
        "b": None,
        "estimator": "RocketClassifier(n_kernels=5, x='a,b')",
        "l": [1, (2, 3)],
        "f": 0.5,
        "d": {"x": 1, "y": "z"},
        "s": "it's",
        "n": -2,
    }
    assert _parse_parameter_info("No parameter info") == {}


def test_load_estimator_attributes(tmp_path):
    """Test collating attributes from estimator attribute files."""
    X = np.zeros((6, 1))
    for dataset in ["d1", "d2"]:
        for resample in range(2):
            y = np.array([0, 1, 0, 1, 0, 1 + dataset.endswith("2")])
            clf = DummyClassifier(random_state=resample).fit(X, y)
            estimator_attributes_to_file(
                clf, _attributes_path(str(tmp_path), "Dummy", dataset, resample)
            )

    save_path = str(tmp_path / "collated")
    attrs = load_estimator_attributes(
        str(tmp_path),
        "Dummy",
        ["d1", "d2"],
        ["random_state", "n_classes_", "classes_", "not_an_attribute"],
        resamples=2,
        save_path=save_path,
    )
    assert (attrs["random_state"].to_numpy() == [[0, 1], [0, 1]]).all()
    assert (attrs["n_classes_"].to_numpy() == [[2, 2], [3, 3]]).all()
    assert attrs["classes_"].loc["d2", 0] == "[0 1 2]"
    assert attrs["not_an_attribute"].isna().all().all()
    assert os.path.exists(f"{save_path}/n_classes_.csv")

    with pytest.raises(FileNotFoundError):
        load_estimator_attributes(str(tmp_path), "Dummy", ["d1"], "n_classes_", 3)

    attrs = load_estimator_attributes(
        str(tmp_path), "Dummy", ["d1"], "n_classes_", 3, error_on_missing=False
    )
    assert attrs["n_classes_"].loc["d1", 1] == 2
    assert np.isnan(attrs["n_classes_"].loc["d1", 2])
