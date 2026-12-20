from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("mechir")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"


class MechirConfig:
    """Configuration manager for the mechir package."""

    _instance = None
    _config = {
        "ignore-official": True,  # default value
        # Add other default config options here
    }

    def __new__(cls):
        # Singleton pattern to ensure only one config instance exists
        if cls._instance is None:
            cls._instance = super(MechirConfig, cls).__new__(cls)
        return cls._instance

    def __call__(self, key, value=None):
        """Get or set a configuration value using function-style access.

        Args:
            key (str): The configuration key
            value (Any, optional): If provided, sets the configuration value

        Returns:
            The configuration value if value=None, otherwise None

        Raises:
            KeyError: If the configuration key doesn't exist
        """
        if key not in self._config:
            raise KeyError(f"Unknown configuration option: {key}")

        if value is not None:
            self._config[key] = value
            return None

        return self._config[key]

    def __getitem__(self, key):
        """Enable dict-style access for getting values: config['key']"""
        if key not in self._config:
            raise KeyError(f"Unknown configuration option: {key}")
        return self._config[key]

    def __setitem__(self, key, value):
        """Enable dict-style access for setting values: config['key'] = value"""
        if key not in self._config:
            raise KeyError(f"Unknown configuration option: {key}")
        self._config[key] = value

    def __contains__(self, key):
        """Enable 'in' operator: 'key' in config"""
        return key in self._config

    def reset(self):
        """Reset all configurations to their default values."""
        self._config = {
            "ignore-official": False,
            # Add other default config options here
        }


config = MechirConfig()

from . import data as data
from . import perturb as perturb
from . import rank_metrics as rank_metrics

# The ranker classes are resolved on first access rather than at import.
#
# `modelling.architectures` and `modelling.hooked` carry this package's own
# encoder implementations, written because TransformerLens 2 had no BERT,
# ELECTRA or DistilBERT support. They import TransformerLens internals that
# 4.x removed, so importing them eagerly made every module in the package --
# including ones with no TransformerLens dependency at all, such as
# `mechir.util` -- fail under 4.x with the same ModuleNotFoundError.
#
# Deferring keeps `from mechir import Cat` working unchanged while letting
# the parts that do not need those internals import on either version. See
# docs/upgrading.md.
_LAZY = {
    "Cat": "mechir.modelling",
    "Dot": "mechir.modelling",
    "GenerativeRanker": "mechir.modelling",
    "LateInteraction": "mechir.modelling",
    "MonoT5": "mechir.modelling",
    "PatchedMixin": "mechir.modelling",
    "RankT5": "mechir.modelling",
    "Splade": "mechir.modelling",
    "conversion": "mechir.modelling.hooked",
    "states": "mechir.modelling.hooked",
}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        value = getattr(import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
