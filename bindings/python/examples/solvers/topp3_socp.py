"""Use TOPP3-SOCP to convert a JAX-defined path into a jerk-limited time-optimal trajectory.

The example solves a third-order ``(a, b)`` profile with ``ScpSolver`` and
the Clarabel SOCP backend. The solver computes the reference profile with
TOPP2-RA by itself.
"""

import numpy as np

import copp_py as copp


def main() -> None:
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise SystemExit(
            'Install JAX to run this example: python -m pip install "copp-py[jax]"'
        ) from exc

    jax.config.update("jax_enable_x64", True)

    dim = 3
    n = 1001
    dt = 1.0e-3

    # 1) Define q(s). Path.from_jax differentiates it up to third order.
    def q_fn(s):
        freq = jnp.array([2.0 * jnp.pi, 3.0 * jnp.pi, 5.0 * jnp.pi], dtype=jnp.float64)
        phase = jnp.array([0.0, 0.3, 0.7], dtype=jnp.float64)
        return jnp.sin(freq * s + phase)

    path = copp.Path.from_jax(q_fn, 0.0, 1.0)
    s = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # 2) A 3-axis robot, and the path on its stations s.
    robot = copp.Robot(dim)
    instance = robot.track(robot.config(), path, s)

    # 3) Every axis keeps -1 <= velocity, acceleration, jerk <= 1. On the
    # stations of the path, the limits become constraint rows.
    upper = np.ones(dim, dtype=np.float64)
    lower = -upper
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, lower),
            component_acceleration=(upper, lower),
            component_jerk=(upper, lower),
        ),
    )
    constraints = instance.generate_constraints(limits)

    # 4) Configure the backend and the outer SCP iteration.
    options = copp.solver.topp3_socp.Options(allow_almost_solved=True)
    # The default is one third-order solve; pass max_iterations=5 for refinement.
    # amax_substitute=True reads the TOPP2-RA reference as a fixed upper bound
    # on a(s) in every solve. Only the solves see these bounds; the constraint
    # rows do not change.
    options_scp = copp.solver.scp.ScpOptions(amax_substitute=True)

    # 5) Solve TOPP3-SOCP with ScpSolver. The interval covers all n stations, with
    # a = b = 0 at both ends and at most one stationary interval next to each
    # end. Without a_ref, the first solve computes the reference profile with
    # TOPP2-RA.
    solver = copp.solver.scp.ScpSolver(
        (instance, constraints),
        (0, n - 1),
        a_boundary=(0.0, 0.0),
        b_boundary=(0.0, 0.0),
        num_stationary_max=1,
    )
    # update_reference=True would make this profile the reference of the next solve.
    result = solver.topp3_socp(options, options_scp=options_scp)
    profile = result.profile

    # 6) Post-process the final profile: (profile, s) -> t(s) -> s(t).
    # t_final is the traversal time; t_s[i] is the time at which s[i] is reached.
    t_final, t_s = copp.interpolation.s_to_t_topp3(s, profile, 0.0)
    # Sample s(t) every dt seconds for plotting or downstream control.
    s_t = copp.interpolation.t_to_s_topp3_uniform(
        s,
        profile,
        t_s,
        dt,
        t0=0.0,
        include_final=True,
    )

    # 7) Print the tutorial summary.
    print("TOPP3-SOCP done.")
    print(f"dim = {dim}, N = {n}")
    print(f"iterations = {result.iterations}, stop_reason = {result.stop_reason!r}")
    print(f"t_final = {t_final:.6f} s")
    print(f"a_profile.len() = {len(profile.a)}")
    print(f"b_profile.len() = {len(profile.b)}")
    print(f"s(t) samples = {len(s_t)}")


if __name__ == "__main__":
    main()
