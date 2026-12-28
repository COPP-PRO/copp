"""COPP3 SOCP solver backed by Clarabel."""

from .._native import (
    ClarabelOptions as Options,
    Copp3ClarabelResult as Result,
    Copp3Problem as Problem,
    Profile3rd as Profile,
)

def solve(problem: Problem, options: Options | None = None) -> Profile:
    """Solve a COPP3 problem with the Clarabel SOCP backend.

    The result is the accepted profile. To inspect the raw Clarabel result,
    use ``solve_expert``.

    Parameters
    ----------
    problem : Copp3Problem
        The problem, usually built on a path instance with a list of
        objectives and a reference profile ``a_linearization``.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    Profile3rd
        The third-order profile ``(a, b)``.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, the
        solver setup fails, or the solver ends with a status that ``options``
        does not accept.
    """
    ...

def solve_expert(problem: Problem, options: Options | None = None) -> Result:
    """Solve a COPP3 problem with Clarabel and return its diagnostics.

    Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
    with a status that ``options`` does not accept: inspect
    ``result.solver_status``, and the profile is ``None``. Errors such as an
    invalid problem or a failed solver setup still raise ``CoppError``.
    ``objective_value`` is the weighted objective of the accepted profile,
    and ``objective_terms`` the unweighted value of each objective.

    Parameters
    ----------
    problem : Copp3Problem
        The problem.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    Copp3ClarabelResult
        The accepted profile or ``None``, the objective values, and the raw
        Clarabel status, vectors, and residuals.
    """
    ...

__all__: list[str]
