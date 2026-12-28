"""Use COPP2-SOCP to solve a second-order convex-objective timing problem.

The example combines traversal-time and thermal-energy objectives under
velocity and acceleration limits, then samples the resulting trajectory in time.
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

    # 2) A 3-axis robot, a point mass per axis, and the path on its stations s.
    robot = copp.Robot(dim, inverse_dynamics=copp.PointMass(dim))
    instance = robot.track(robot.config(), path, s)

    # 3) Every axis keeps -1 <= velocity, acceleration <= 1. On the stations of
    # the path, the limits become constraint rows.
    upper = np.ones(dim, dtype=np.float64)
    lower = -upper
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, lower),
            component_acceleration=(upper, lower),
        ),
    )
    constraints = instance.generate_constraints(limits)

    # 4) Build COPP2 problem and solve COPP2-SOCP with Clarabel.
    # Here we use a hybrid objective: 1.0 * time + 0.1 * thermal energy.
    # The thermal energy uses the torque of the robot, and with it the
    # dynamics: the point mass of step 2, tau = ddq. A real robot passes its
    # own inverse dynamics to `copp.Robot`.
    objectives = [
        copp.objective.Time(1.0),
        copp.objective.ThermalEnergy(0.1, np.ones(dim, dtype=np.float64)),
    ]
    problem = copp.solver.copp2_socp.Problem(
        (instance, constraints),
        objectives,
        idx_s_interval=(0, n - 1),
        a_boundary=(0.0, 0.0),
    )
    options = copp.solver.copp2_socp.Options(
        allow_almost_solved=True,
        allow_insufficient_progress=True,
    )
    a_socp = copp.solver.copp2_socp.solve(problem, options)

    # 5) Post-process COPP2-SOCP results: a(s) -> t(s) -> s(t).
    t_final, t_s = copp.interpolation.s_to_t_topp2(s, a_socp, 0.0)
    s_t = copp.interpolation.t_to_s_topp2_uniform(
        s,
        a_socp,
        t_s,
        dt,
        t0=0.0,
        include_final=True,
    )

    # 6) Print the tutorial summary.
    print("COPP2-SOCP done.")
    print(f"dim = {dim}, N = {n}")
    print(f"t_final = {t_final:.6f} s")
    print(f"a_profile.len() = {len(a_socp)}")
    print(f"s(t) samples = {len(s_t)}")


if __name__ == "__main__":
    main()
