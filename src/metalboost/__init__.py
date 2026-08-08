"""Metal-accelerated gradient boosted trees for Apple Silicon.

Use the explicit ``MetalXGB*`` names when MetalBoost and upstream XGBoost share
an environment.  ``XGBRegressor`` and ``XGBClassifier`` aliases make migration
of isolated training scripts a one-line import change.
"""

from ._native import MetalBackendError, metal_is_available
from .estimators import MetalXGBClassifier, MetalXGBRegressor

XGBRegressor = MetalXGBRegressor
XGBClassifier = MetalXGBClassifier

__all__ = [
    "MetalBackendError",
    "MetalXGBClassifier",
    "MetalXGBRegressor",
    "XGBClassifier",
    "XGBRegressor",
    "metal_is_available",
]

__version__ = "0.1.0"
