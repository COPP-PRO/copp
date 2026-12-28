from .._native import (
    Bound,
    KinematicLimits,
    LimitSet,
    PathInstance,
    PointMass,
    Robot,
    SignedBound,
    Space,
    TorqueCoefficients,
    TorqueLimits,
)
from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_robot.__doc__

__all__ = [
    "Bound",
    "KinematicLimits",
    "LimitSet",
    "PathInstance",
    "PointMass",
    "Robot",
    "SignedBound",
    "Space",
    "TorqueCoefficients",
    "TorqueLimits",
]
