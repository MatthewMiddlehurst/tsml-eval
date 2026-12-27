"""Convolution based regression estimators."""

__all__ = [
    "ArsenalEnsembleRegressor",
    "MultiHeadArsenalRegressor",
    "RDSArsenalRegressor",
    "RocketXGBoostRegressor",
    "SpecialistArsenalRegressor",
]

from tsml_eval.estimators.regression.convolution_based._arsenal_ensemble import (
    ArsenalEnsembleRegressor,
)
from tsml_eval.estimators.regression.convolution_based._multihead_arsenal import (
    MultiHeadArsenalRegressor,
)
from tsml_eval.estimators.regression.convolution_based._rds_arsenal import (
    RDSArsenalRegressor,
)
from tsml_eval.estimators.regression.convolution_based._rocket_xgboost import (
    RocketXGBoostRegressor,
)
from tsml_eval.estimators.regression.convolution_based._specialist_arsenal import (
    SpecialistArsenalRegressor,
)
