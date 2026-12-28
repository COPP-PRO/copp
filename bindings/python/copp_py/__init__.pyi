"""Python interface for copp-py.

Import the package as::

    import copp_py as copp

The public package follows the Rust crate layout. Core modeling types are
available through focused namespaces such as ``copp.path``, ``copp.robot``,
``copp.constraints``, ``copp.objective``, ``copp.interpolation``, and
``copp.clarabel``. Solver entry points live under ``copp.solver`` with one
module per algorithm, for example ``copp.solver.topp2_ra.solve`` and
``copp.solver.copp3_socp.solve``.

A few frequently used core types are also re-exported at the package root for
interactive use. Solver-specific problem, option, result, and function names
are intentionally kept inside their algorithm modules.
"""

from . import clarabel as clarabel
from . import constraints as constraints
from . import core as core
from . import interpolation as interpolation
from . import objective as objective
from . import path as path
from . import robot as robot
from . import solver as solver
from .core import (
    ConstraintError as ConstraintError,
    CoppError as CoppError,
    InfeasibleError as InfeasibleError,
    MatrixLayout as MatrixLayout,
    OutOfRangeMode as OutOfRangeMode,
    Parametrization as Parametrization,
    PathError as PathError,
    SolverError as SolverError,
    UnboundedError as UnboundedError,
    Verbosity as Verbosity,
    VerbosityOutput as VerbosityOutput,
    __version__ as __version__,
    set_verbosity_log_file as set_verbosity_log_file,
    set_verbosity_output as set_verbosity_output,
    verbosity_log_file as verbosity_log_file,
    verbosity_output as verbosity_output,
    version as version,
)
from .constraints import Constraints as Constraints
from .interpolation import Profile3rd as Profile3rd
from .path import (
    Path as Path,
    PathDerivatives as PathDerivatives,
    SmoothingConfig as SmoothingConfig,
    SmoothingReport as SmoothingReport,
    SplineConfig as SplineConfig,
)
from .robot import (
    Bound as Bound,
    KinematicLimits as KinematicLimits,
    LimitSet as LimitSet,
    PathInstance as PathInstance,
    PointMass as PointMass,
    Robot as Robot,
    SignedBound as SignedBound,
    Space as Space,
    TorqueCoefficients as TorqueCoefficients,
    TorqueLimits as TorqueLimits,
)

__all__: list[str]
