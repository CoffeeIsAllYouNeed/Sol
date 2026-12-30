import importlib
from types import ModuleType

try:
    from sklearn.base import BaseEstimator, ClassifierMixin

    SKLEARN_INSTALLED = True
except ImportError:
    BaseEstimator = object
    ClassifierMixin = object
    SKLEARN_INSTALLED = False


def import_optional(
        module: str,
        extra: str
    ) -> ModuleType:

    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is required here: pip install sol-algorithm[{extra}]") from error


def import_optuna() -> ModuleType:
    return import_optional("optuna", "tuning")


def import_torch() -> ModuleType:
    return import_optional("torch", "retuning")


def import_pyplot() -> ModuleType:
    return import_optional("matplotlib.pyplot", "plotting")
