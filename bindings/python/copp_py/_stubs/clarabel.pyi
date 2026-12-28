from __future__ import annotations

from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import NDArray

from .core import ClarabelDirectSolveMethod, ClarabelDirectSolveMethodLike, ClarabelSolverStatus, Verbosity, VerbosityLike
from .interpolation import Profile3rd

class ClarabelLinearSolverInfo:
    """Linear-solver metadata reported by Clarabel."""

    @property
    def method(self) -> ClarabelDirectSolveMethod:
        """Return the direct linear-solver method."""
        ...

    @property
    def threads(self) -> int:
        """Return the number of solver threads used."""
        ...

    @property
    def direct(self) -> bool:
        """Return whether a direct factorization method was used."""
        ...

    @property
    def nnz_a(self) -> int:
        """Return the number of nonzeros in the linear system."""
        ...

    @property
    def nnz_l(self) -> int:
        """Return the number of nonzeros in the factored system."""
        ...


class ClarabelSettings:
    """Raw Clarabel numerical settings for the solvers of the Clarabel backend.

    Defaults follow COPP's Clarabel policy: standard Clarabel tolerances with
    ``equilibrate_max_iter=20`` and ``verbose=False``.
    """

    max_iter: int
    time_limit: float
    verbose: bool
    max_step_fraction: float
    tol_gap_abs: float
    tol_gap_rel: float
    tol_feas: float
    tol_infeas_abs: float
    tol_infeas_rel: float
    tol_ktratio: float
    reduced_tol_gap_abs: float
    reduced_tol_gap_rel: float
    reduced_tol_feas: float
    reduced_tol_infeas_abs: float
    reduced_tol_infeas_rel: float
    reduced_tol_ktratio: float
    equilibrate_enable: bool
    equilibrate_max_iter: int
    equilibrate_min_scaling: float
    equilibrate_max_scaling: float
    linesearch_backtrack_step: float
    min_switch_step_length: float
    min_terminate_step_length: float
    max_threads: int
    direct_kkt_solver: bool

    @property
    def direct_solve_method(self) -> ClarabelDirectSolveMethod:
        """Return the direct linear-solver method."""
        ...

    @direct_solve_method.setter
    def direct_solve_method(self, value: ClarabelDirectSolveMethodLike) -> None:
        ...

    static_regularization_enable: bool
    static_regularization_constant: float
    static_regularization_proportional: float
    dynamic_regularization_enable: bool
    dynamic_regularization_eps: float
    dynamic_regularization_delta: float
    iterative_refinement_enable: bool
    iterative_refinement_reltol: float
    iterative_refinement_abstol: float
    iterative_refinement_max_iter: int
    iterative_refinement_stop_ratio: float
    presolve_enable: bool
    input_sparse_dropzeros: bool

    def __init__(
        self,
        *,
        max_iter: int = 200,
        time_limit: float = np.inf,
        verbose: bool = False,
        max_step_fraction: float = 0.99,
        tol_gap_abs: float = 1.0e-8,
        tol_gap_rel: float = 1.0e-8,
        tol_feas: float = 1.0e-8,
        tol_infeas_abs: float = 1.0e-8,
        tol_infeas_rel: float = 1.0e-8,
        tol_ktratio: float = 1.0e-6,
        reduced_tol_gap_abs: float = 5.0e-5,
        reduced_tol_gap_rel: float = 5.0e-5,
        reduced_tol_feas: float = 1.0e-4,
        reduced_tol_infeas_abs: float = 5.0e-12,
        reduced_tol_infeas_rel: float = 5.0e-5,
        reduced_tol_ktratio: float = 1.0e-4,
        equilibrate_enable: bool = True,
        equilibrate_max_iter: int = 20,
        equilibrate_min_scaling: float = 1.0e-4,
        equilibrate_max_scaling: float = 1.0e4,
        linesearch_backtrack_step: float = 0.8,
        min_switch_step_length: float = 0.1,
        min_terminate_step_length: float = 1.0e-4,
        max_threads: int = 0,
        direct_kkt_solver: bool = True,
        direct_solve_method: ClarabelDirectSolveMethodLike = ClarabelDirectSolveMethod.AUTO,
        static_regularization_enable: bool = True,
        static_regularization_constant: float = 1.0e-8,
        static_regularization_proportional: float = 4.930380657631324e-32,
        dynamic_regularization_enable: bool = True,
        dynamic_regularization_eps: float = 1.0e-13,
        dynamic_regularization_delta: float = 2.0e-7,
        iterative_refinement_enable: bool = True,
        iterative_refinement_reltol: float = 1.0e-13,
        iterative_refinement_abstol: float = 1.0e-12,
        iterative_refinement_max_iter: int = 10,
        iterative_refinement_stop_ratio: float = 5.0,
        presolve_enable: bool = True,
        input_sparse_dropzeros: bool = False,
    ) -> None:
        ...


class ClarabelOptions:
    """Shared options for Clarabel-backed SOCP solvers.

    Defaults:
    ``verbosity=Verbosity.SILENT``, ``allow_almost_solved=True``,
    ``allow_max_iterations=False``, ``allow_max_time=False``,
    ``allow_callback_terminated=False``, and
    ``allow_insufficient_progress=False``.

    The ``allow_*`` flags choose which final Clarabel statuses count as a
    usable result besides ``Solved``. Low-level Clarabel numerical settings
    are stored as a ``ClarabelSettings`` value and default to COPP's standard
    settings. When ``verbosity`` is ``SILENT`` or ``SUMMARY``, Clarabel's own
    log stays off even if ``clarabel_settings.verbose`` is true.
    """

    @property
    def verbosity(self) -> Verbosity:
        """Return the diagnostic verbosity level."""
        ...

    @verbosity.setter
    def verbosity(self, value: VerbosityLike) -> None:
        ...

    allow_almost_solved: bool
    """Return whether the Clarabel status ``AlmostSolved`` is accepted as usable."""

    allow_max_iterations: bool
    """Return whether the Clarabel status ``MaxIterations`` is accepted as usable."""

    allow_max_time: bool
    """Return whether the Clarabel status ``MaxTime`` is accepted as usable."""

    allow_callback_terminated: bool
    """Return whether the Clarabel status ``CallbackTerminated`` is accepted as usable."""

    allow_insufficient_progress: bool
    """Return whether the Clarabel status ``InsufficientProgress`` is accepted as usable."""

    @property
    def clarabel_settings(self) -> ClarabelSettings:
        """Return a copy of the raw Clarabel numerical settings.

        Changing the copy does not change these options: assign the modified
        settings back to ``options.clarabel_settings``, or pass them to the
        constructor.
        """
        ...

    @clarabel_settings.setter
    def clarabel_settings(self, value: ClarabelSettings) -> None:
        ...

    def __init__(
        self,
        *,
        verbosity: VerbosityLike = Verbosity.SILENT,
        allow_almost_solved: bool = True,
        allow_max_iterations: bool = False,
        allow_max_time: bool = False,
        allow_callback_terminated: bool = False,
        allow_insufficient_progress: bool = False,
        clarabel_settings: ClarabelSettings | None = None,
    ) -> None:
        ...


class Copp2SocpResult:
    """Expert result of COPP2-SOCP with raw Clarabel diagnostics.

    ``copp_py.solver.copp2_socp.solve_expert`` returns it. ``a``,
    ``objective_value``, and ``objective_terms`` are ``None`` when the
    solver status is not accepted by the given ``ClarabelOptions``; the raw
    Clarabel vectors are available either way.
    """

    @property
    def a(self) -> NDArray[np.float64] | None:
        """Return the accepted ``a`` profile, or ``None`` when unavailable."""
        ...

    @property
    def x(self) -> NDArray[np.float64]:
        """Return the raw Clarabel primal solution vector."""
        ...

    @property
    def z(self) -> NDArray[np.float64]:
        """Return the raw Clarabel dual solution vector."""
        ...

    @property
    def s(self) -> NDArray[np.float64]:
        """Return the raw Clarabel primal-cone slack vector."""
        ...

    @property
    def solver_status(self) -> ClarabelSolverStatus:
        """Return the final Clarabel solver status."""
        ...

    @property
    def obj_val(self) -> float:
        """Return the primal objective value reported by Clarabel."""
        ...

    @property
    def obj_val_dual(self) -> float:
        """Return the dual objective value reported by Clarabel."""
        ...

    @property
    def solve_time(self) -> float:
        """Return Clarabel solve time in seconds."""
        ...

    @property
    def iterations(self) -> int:
        """Return the number of interior-point iterations."""
        ...

    @property
    def r_prim(self) -> float:
        """Return the primal residual reported by Clarabel."""
        ...

    @property
    def r_dual(self) -> float:
        """Return the dual residual reported by Clarabel."""
        ...

    @property
    def linsolver(self) -> ClarabelLinearSolverInfo:
        """Return linear-solver metadata reported by Clarabel."""
        ...

    @property
    def objective_value(self) -> float | None:
        """Return the weighted objective value computed from the accepted ``a``, or ``None``."""
        ...

    @property
    def objective_terms(self) -> NDArray[np.float64] | None:
        """Return the unweighted value of each objective, computed from the accepted ``a``, or ``None``."""
        ...


class Copp3ClarabelResult:
    """Expert result of the third-order Clarabel solvers.

    The ``solve_expert`` functions of ``copp_py.solver.topp3_lp``,
    ``copp_py.solver.topp3_socp``, and ``copp_py.solver.copp3_socp`` return
    it. ``profile`` is ``None`` when the solver status is not accepted by the
    given ``ClarabelOptions``; the raw Clarabel vectors are available either
    way. TOPP3-LP and TOPP3-SOCP have no objective list, so
    ``objective_value`` and ``objective_terms`` are ``None`` for them.
    """

    @property
    def profile(self) -> Profile3rd | None:
        """Return the accepted profile, or ``None`` when unavailable."""
        ...

    @property
    def x(self) -> NDArray[np.float64]:
        """Return the raw Clarabel primal solution vector."""
        ...

    @property
    def z(self) -> NDArray[np.float64]:
        """Return the raw Clarabel dual solution vector."""
        ...

    @property
    def s(self) -> NDArray[np.float64]:
        """Return the raw Clarabel primal-cone slack vector."""
        ...

    @property
    def solver_status(self) -> ClarabelSolverStatus:
        """Return the final Clarabel solver status."""
        ...

    @property
    def obj_val(self) -> float:
        """Return the primal objective value reported by Clarabel."""
        ...

    @property
    def obj_val_dual(self) -> float:
        """Return the dual objective value reported by Clarabel."""
        ...

    @property
    def solve_time(self) -> float:
        """Return Clarabel solve time in seconds."""
        ...

    @property
    def iterations(self) -> int:
        """Return the number of interior-point iterations."""
        ...

    @property
    def r_prim(self) -> float:
        """Return the primal residual reported by Clarabel."""
        ...

    @property
    def r_dual(self) -> float:
        """Return the dual residual reported by Clarabel."""
        ...

    @property
    def linsolver(self) -> ClarabelLinearSolverInfo:
        """Return linear-solver metadata reported by Clarabel."""
        ...

    @property
    def objective_value(self) -> float | None:
        """Return the weighted objective value, or ``None`` for TOPP3 solvers and when no profile is accepted."""
        ...

    @property
    def objective_terms(self) -> NDArray[np.float64] | None:
        """Return the unweighted value of each objective, or ``None`` for TOPP3 solvers and when no profile is accepted."""
        ...

