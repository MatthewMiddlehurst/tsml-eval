"""Utilities for results evaluation."""

__all__ = [
    "load_estimator_results",
    "estimator_results_to_dict",
    "load_estimator_results_to_dict",
    "estimator_results_to_array",
    "load_estimator_results_to_array",
    "load_estimator_parameters",
    "load_estimator_attributes",
]

import ast
import glob
import os
import re

import numpy as np
import pandas as pd
from aeon.benchmarking.results_loaders import (
    _results_dict_to_array as _aeon_results_dict_to_array,
)

from tsml_eval.evaluation.multiple_estimator_evaluation import (
    _create_results_dictionary,
    _load_by_problem_init,
)
from tsml_eval.evaluation.storage import (
    load_classifier_results,
    load_clusterer_results,
    load_forecaster_results,
    load_regressor_results,
)
from tsml_eval.utils.experiments import _attributes_path
from tsml_eval.utils.results_validation import (
    _check_classification_third_line,
    _check_clustering_third_line,
    _check_forecasting_third_line,
    _check_regression_third_line,
)


def load_estimator_results(file_path, calculate_stats=True, verify_values=True):
    """
    Load and return estimator results from a specified file.

    This function reads a file containing estimator results and reconstructs the
    EstimatorResults object. It optionally calculates performance statistics and
    verifies values based on the loaded data.

    Parameters
    ----------
    file_path : str
        The path to the file from which estimator results should be loaded. The file
        should be a tsml formatted estimator results file.
    calculate_stats : bool, default=True
        Whether to calculate performance statistics from the loaded results.
    verify_values : bool, default=True
        If the function should perform verification of the loaded values.

    Returns
    -------
    er : EstimatorResults
        A EstimatorResults object containing the results loaded from the file.
    """
    with open(file_path) as f:
        lines = [next(f) for _ in range(3)]

    if _check_classification_third_line(lines[2]):
        return load_classifier_results(
            file_path, calculate_stats=calculate_stats, verify_values=verify_values
        )
    elif _check_clustering_third_line(lines[2]):
        return load_clusterer_results(
            file_path, calculate_stats=calculate_stats, verify_values=verify_values
        )
    elif _check_regression_third_line(lines[2]):
        return load_regressor_results(
            file_path, calculate_stats=calculate_stats, verify_values=verify_values
        )
    elif _check_forecasting_third_line(lines[2]):
        return load_forecaster_results(
            file_path, calculate_stats=calculate_stats, verify_values=verify_values
        )
    else:
        raise ValueError("Unable to determine the type of results file.")


def estimator_results_to_dict(estimator_results, measure):
    """Convert a list of EstimatorResults objects to a dictionary of metrics.

    Follows the output format of ``aeon`` dict results loaders.

    Parameters
    ----------
    estimator_results : list of EstimatorResults
        The results to convert.
    measure : str
        A valid metric attribute from the relevant EstimatorResults object.
        Dependent on the task, i.e. for classification, "accuracy", "auroc", "balacc",
        and regression, "mse", "mae", "r2".

    Returns
    -------
    results: dict
        Dictionary with estimator name keys containing another dictionary.
        Sub-dictionary consists of dataset name keys and contains of scores for each
        dataset.
    """
    res_dict = _create_results_dictionary(estimator_results)
    return _results_dictionary_to_measure(res_dict, measure)


def _results_dictionary_to_measure(res_dict, measure):
    resamples = None
    for estimator in res_dict:
        for dataset in res_dict[estimator]:
            if len(res_dict[estimator][dataset].keys()) != 1:
                raise ValueError(
                    "The split value for all results must be the same i.e. "
                    "no mixing of train and test results. Found: "
                    f"{res_dict[estimator][dataset].keys()} for {estimator}/{dataset}"
                )

            for split in res_dict[estimator][dataset]:
                values = []
                keys = list(res_dict[estimator][dataset][split].keys())
                if resamples is None:
                    resamples = keys
                else:
                    if resamples != keys:
                        raise ValueError(
                            "The resample_id values for each estimator/dataset "
                            f"combination must be the same. Expected: {resamples}, "
                            f"found: {keys} for {estimator}/{dataset}"
                        )

                for resample in res_dict[estimator][dataset][split]:
                    res = res_dict[estimator][dataset][split][resample]
                    res.calculate_statistics()
                    values.append(getattr(res, measure))

                values = np.array(values) if len(values) > 1 else values[0]
                res_dict[estimator][dataset] = values

    return res_dict


def load_estimator_results_to_dict(
    load_path,
    estimator_names,
    dataset_names,
    measure,
    resamples=None,
    split="test",
    error_on_missing=True,
):
    """Load and convert EstimatorResults objects to a dictionary of metrics.

    Follows the output format of ``aeon`` dict results loaders.

    Parameters
    ----------
    load_path : str or list of str
        The path to the collection of estimator result files to convert.
        If load_path is a list, it will load results from each path in the list. It
        is expected that estimator_names and dataset_names are lists of lists with
        the same length as load_path.
    estimator_names : list of str, or list of list
        The names of the estimators to convert.
        If load_path is a list, estimator_names must be a list of lists with the same
        length as load_path.
    dataset_names : str, list of str or list of list
        The names of the datasets to convert. If a list of strings, each item is the
        name of a dataset. If a string, it is the path to a file containing the names
        of the datasets, one per line.
        If load_path is a list, dataset_names must be a list of lists with the same
        length as load_path.
    measure : str
        A valid metric attribute from the relevant EstimatorResults object.
        Dependent on the task, i.e. for classification, "accuracy", "auroc", "balacc",
        and regression, "mse", "mae", "r2".
    resamples : int or list of int, default=None
        The resamples to load. If int, loads resamples 0 to resamples-1.
        For 1 or None, only the loaded score is returned.
        For 2 or more, a np.ndarray of scores for all resamples up to resamples are
        returned.
    split : str, default="test"
        The split to load results for, appears at the start of the results file name.
        Should be one of "train", "test" in most circumstances.
    error_on_missing : bool, default=True
        Whether to raise an error if a results file is missing. If False, an
        estimator/dataset combination with any missing resample is left out of the
        output.

    Returns
    -------
    results: dict
        Dictionary with estimator name keys containing another dictionary.
        Sub-dictionary consists of dataset name keys and contains of scores for each
        dataset.
    """
    res_dict, _, _ = _load_results_dictionary(
        load_path,
        estimator_names,
        dataset_names,
        measure,
        resamples,
        split,
        error_on_missing,
    )
    return res_dict


def _load_results_dictionary(
    load_path,
    estimator_names,
    dataset_names,
    measure,
    resamples,
    split,
    error_on_missing,
):
    load_path, estimator_names, dataset_names, resamples = _load_by_problem_init(
        "estimator", load_path, estimator_names, dataset_names, resamples
    )

    estimator_results = []
    names = []
    all_estimators = []
    all_datasets = []
    for i, path in enumerate(load_path):
        for estimator_name in estimator_names[i]:
            if estimator_name not in all_estimators:
                all_estimators.append(estimator_name)

            for dataset_name in dataset_names[i]:
                if dataset_name not in all_datasets:
                    all_datasets.append(dataset_name)

                dataset_results = []
                for resample in resamples:
                    try:
                        result = load_estimator_results(
                            f"{path}/{estimator_name}/Predictions/"
                            f"{dataset_name}/{split}Resample{resample}.csv",
                        )
                    except FileNotFoundError:
                        if error_on_missing:
                            raise
                        dataset_results = None
                        break

                    result.dataset_name = dataset_name
                    dataset_results.append(result)

                if dataset_results is not None:
                    estimator_results.extend(dataset_results)
                    names.extend([estimator_name] * len(dataset_results))

    res_dict = _results_dictionary_to_measure(
        _create_results_dictionary(estimator_results, estimator_names=names), measure
    )
    res_dict = {name: res_dict.get(name, {}) for name in all_estimators}
    return res_dict, all_estimators, all_datasets


def estimator_results_to_array(estimator_results, measure, include_missing=False):
    """Convert a list of EstimatorResults objects to an array of metrics.

    Follows the output format of ``aeon`` array results loaders.

    Parameters
    ----------
    estimator_results : list of EstimatorResults
        The results to convert.
    measure : str
        A valid metric attribute from the relevant EstimatorResults object.
        Dependent on the task, i.e. for classification, "accuracy", "auroc", "balacc",
        and regression, "mse", "mae", "r2".
    include_missing : bool, default=False
        Whether to include datasets with missing results in the output.
        If False, the whole problem is ignored if any estimator is missing results it.
        If True, NaN is returned instead of a score in missing cases.

    Returns
    -------
    results: 2D numpy array
        Array of scores. Each column is a results for an estimator, each row a dataset.
        For multiple resamples, these scores are averaged.
    dataset_names: list of str
        List of dataset names that were retained.
    estimator_names: list of str
        List of estimator names that were retained.
    """
    res_dict = estimator_results_to_dict(estimator_results, measure)
    return _results_dict_to_array(res_dict, None, None, include_missing)


def load_estimator_results_to_array(
    load_path,
    estimator_names,
    dataset_names,
    measure,
    resamples=None,
    split="test",
    error_on_missing=True,
    include_missing=False,
):
    """Load and convert EstimatorResults objects to an array of metrics.

    Follows the output format of ``aeon`` array results loaders.

    Parameters
    ----------
    load_path : str or list of str
        The path to the collection of estimator result files to convert.
        If load_path is a list, it will load results from each path in the list. It
        is expected that estimator_names and dataset_names are lists of lists with
        the same length as load_path.
    estimator_names : list of str, or list of list
        The names of the estimators to convert.
        If load_path is a list, estimator_names must be a list of lists with the same
        length as load_path.
    dataset_names : str, list of str or list of list
        The names of the datasets to convert. If a list of strings, each item is the
        name of a dataset. If a string, it is the path to a file containing the names
        of the datasets, one per line.
        If load_path is a list, dataset_names must be a list of lists with the same
        length as load_path.
    measure : str
        A valid metric attribute from the relevant EstimatorResults object.
        Dependent on the task, i.e. for classification, "accuracy", "auroc", "balacc",
        and regression, "mse", "mae", "r2".
    resamples : int or list of int, default=None
        The resamples to load. If int, loads resamples 0 to resamples-1.
        For 1 or None, only the loaded score is returned.
        For 2 or more, the scores of all resamples up to resamples are averaged and
        returned.
    split : str, default="test"
        The split to load results for, appears at the start of the results file name.
        Should be one of "train", "test" in most circumstances.
    error_on_missing : bool, default=True
        Whether to raise an error if a results file is missing. If False, an
        estimator/dataset combination with any missing resample is treated as
        missing, see ``include_missing``.
    include_missing : bool, default=False
        Whether to include datasets with missing results in the output. Only used
        when ``error_on_missing`` is False.
        If False, the whole problem is ignored if any estimator is missing results it.
        If True, NaN is returned instead of a score in missing cases.

    Returns
    -------
    results: 2D numpy array
        Array of scores. Each column is a results for an estimator, each row a dataset.
        For multiple resamples, these scores are averaged.
    dataset_names: list of str
        List of dataset names that were retained.
    estimator_names: list of str
        List of estimator names that were retained.
    """
    res_dict, all_estimators, all_datasets = _load_results_dictionary(
        load_path,
        estimator_names,
        dataset_names,
        measure,
        resamples,
        split,
        error_on_missing,
    )
    return _results_dict_to_array(
        res_dict, all_estimators, all_datasets, include_missing
    )


def load_estimator_parameters(
    load_path,
    estimator_name,
    dataset_names,
    parameter_names,
    resamples=1,
    split="test",
    save_path=None,
    error_on_missing=True,
):
    """Collate estimator parameters from results files over datasets and resamples.

    Reads the parameter dictionary on the second line of each results file. Expects
    the tsml-eval file structure of
    {load_path}/{estimator_name}/Predictions/{dataset}/{split}Resample{resample}.csv.

    Parameters
    ----------
    load_path : str
        The path to the directory containing the estimator results directory.
    estimator_name : str
        The name of the estimator directory to load results from.
    dataset_names : str or list of str
        The names of the datasets to load. If a string, it is the path to a file
        containing the names of the datasets, one per line.
    parameter_names : str or list of str
        The names of the parameters to collate, as keys of the parameter dictionary.
    resamples : int or list of int, default=1
        The resamples to load. If int, loads resamples 0 to resamples-1.
    split : str, default="test"
        The split to load results for, appears at the start of the results file name.
    save_path : str or None, default=None
        If not None, a {parameter}.csv file is written to this directory for each
        parameter.
    error_on_missing : bool, default=True
        Whether to raise an error if a results file is missing. If False, values for
        missing files are NaN.

    Returns
    -------
    parameters : dict of pandas.DataFrame
        Dictionary with parameter name keys. Each DataFrame has a row for each
        dataset and a column for each resample. Values which are missing or None are
        NaN. Values which are not Python literals, such as estimator objects, are
        kept as strings.
    """

    def _read(dataset_name, resample):
        with open(
            f"{load_path}/{estimator_name}/Predictions/{dataset_name}/"
            f"{split}Resample{resample}.csv"
        ) as f:
            next(f)
            return _parse_parameter_info(next(f))

    return _collate_values(
        _read, dataset_names, parameter_names, resamples, save_path, error_on_missing
    )


def load_estimator_attributes(
    load_path,
    estimator_name,
    dataset_names,
    attribute_names,
    resamples=1,
    save_path=None,
    error_on_missing=True,
):
    """Collate fitted estimator attributes over datasets and resamples.

    Reads the attribute files written when running experiments with
    ``write_attributes`` enabled, i.e.
    {load_path}/{estimator_name}/Workspace/{dataset}/Resample{resample}/. Only the
    top level estimator attribute file is read, not the files for sub-estimators.

    Parameters
    ----------
    load_path : str
        The path to the directory containing the estimator results directory.
    estimator_name : str
        The name of the estimator directory to load attributes from.
    dataset_names : str or list of str
        The names of the datasets to load. If a string, it is the path to a file
        containing the names of the datasets, one per line.
    attribute_names : str or list of str
        The names of the attributes to collate.
    resamples : int or list of int, default=1
        The resamples to load. If int, loads resamples 0 to resamples-1.
    save_path : str or None, default=None
        If not None, a {attribute}.csv file is written to this directory for each
        attribute.
    error_on_missing : bool, default=True
        Whether to raise an error if an attribute file is missing. If False, values
        for missing files are NaN.

    Returns
    -------
    attributes : dict of pandas.DataFrame
        Dictionary with attribute name keys. Each DataFrame has a row for each
        dataset and a column for each resample. Values which are missing or None are
        NaN. Values which are not Python literals, such as arrays, are kept as
        strings.
    """

    def _read(dataset_name, resample):
        path = _attributes_path(load_path, estimator_name, dataset_name, resample)
        files = glob.glob(f"{path}/*.txt")
        if len(files) == 0:
            raise FileNotFoundError(f"No attribute file found in {path}.")
        elif len(files) > 1:
            raise ValueError(f"Multiple attribute files found in {path}: {files}.")
        return _read_attribute_file(files[0])

    return _collate_values(
        _read, dataset_names, attribute_names, resamples, save_path, error_on_missing
    )


def _collate_values(
    read_values, dataset_names, names, resamples, save_path, error_on_missing
):
    if isinstance(dataset_names, str):
        with open(dataset_names) as f:
            dataset_names = [d.strip() for d in f.readlines() if d.strip() != ""]
    if isinstance(names, str):
        names = [names]
    if isinstance(resamples, int):
        resamples = list(range(resamples))
    else:
        resamples = list(resamples)

    values = {
        name: pd.DataFrame(np.nan, index=dataset_names, columns=resamples, dtype=object)
        for name in names
    }
    for dataset_name in dataset_names:
        for resample in resamples:
            try:
                file_values = read_values(dataset_name, resample)
            except FileNotFoundError:
                if error_on_missing:
                    raise
                continue

            for name in names:
                if name in file_values:
                    values[name].at[dataset_name, resample] = file_values[name]

    for name in names:
        values[name] = values[name].infer_objects()
        values[name].index.name = "dataset"

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        for name in names:
            values[name].to_csv(f"{save_path}/{name}.csv")

    return values


def _parse_parameter_info(parameter_info):
    """Split a written parameter dictionary into its top level items.

    The dictionary is written using str, so it may contain values which cannot be
    read with ast.literal_eval as a whole, i.e. inf or estimator objects.
    """
    parameter_info = parameter_info.strip()
    if not (parameter_info.startswith("{") and parameter_info.endswith("}")):
        return {}
    parameter_info = parameter_info[1:-1]

    items = []
    depth = 0
    quote = None
    start = 0
    for i, c in enumerate(parameter_info):
        if quote is not None:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            items.append(parameter_info[start:i])
            start = i + 1
    items.append(parameter_info[start:])

    parameters = {}
    for item in items:
        key, sep, value = item.partition(":")
        if sep:
            parameters[key.strip().strip("'\"")] = _parse_value(value.strip())
    return parameters


def _read_attribute_file(path):
    """Read the attribute: value lines of a file from estimator_attributes_to_file."""
    attributes = {}
    current = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            match = re.match(r"([A-Za-z_]\w*): (.*)$", line)
            if match is not None:
                current = match.group(1)
                attributes[current] = [match.group(2)]
            elif current is not None and not line.startswith("    See "):
                # value written over multiple lines, i.e. a numpy array
                attributes[current].append(line)

    return {
        k: _parse_value(v[0] if len(v) == 1 else " ".join(s.strip() for s in v))
        for k, v in attributes.items()
    }


def _parse_value(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass

    if value in ("inf", "-inf", "nan"):
        return float(value)

    # numpy scalars are written as i.e. np.float64(0.5)
    match = re.fullmatch(r"np\.\w+\((.*)\)", value)
    if match is not None:
        return _parse_value(match.group(1))

    return value


def _results_dict_to_array(results_dict, estimators, datasets, include_missing):
    if estimators is None:
        estimators = list(results_dict.keys())
    if datasets is None:
        datasets = []
        for est in results_dict:
            datasets.extend(results_dict[est].keys())
        datasets = set(datasets)

    arr, datasets = _aeon_results_dict_to_array(
        results_dict, estimators, datasets, include_missing=include_missing
    )
    return arr, datasets, estimators
