from . import _native
from ._native import Linear, ThermalEnergy, Time, TotalVariationTorque

# The docstring is written in the extension module, with those of the classes.
__doc__ = _native._doc_objective.__doc__

__all__ = [
    "Linear",
    "ThermalEnergy",
    "Time",
    "TotalVariationTorque",
]
