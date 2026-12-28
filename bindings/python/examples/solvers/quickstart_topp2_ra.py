"""Pure-NumPy quickstart for TOPP2-RA with zero optional dependencies.

This example builds a 3-DOF quintic spline path directly from NumPy waypoints
using ``Path.from_waypoints``, turns symmetric velocity and acceleration
limits into constraint rows, solves TOPP2-RA, converts the resulting ``a(s)``
profile to uniform time samples ``s(t)``, and audits constraint satisfaction.
"""

import numpy as np

import copp_py as copp


def main() -> None:
    # 1) Build a smooth 3-DOF waypoint path using only NumPy (no JAX/CasADi required).
    waypoints = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.6, 0.2],
            [1.0, 0.2, 0.8],
            [1.5, 0.9, 0.4],
            [2.0, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    dim = waypoints.shape[1]
    n = 401
    dt = 1.0e-3

    path = copp.Path.from_waypoints(waypoints, order=5)
    s = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # 2) A 3-axis robot, and the path on its stations s.
    robot = copp.Robot(dim)
    instance = robot.track(robot.config(), path, s)

    # 3) Every axis keeps symmetric velocity/acceleration bounds. On the
    # stations of the path, the limits become constraint rows.
    vel_lim = np.array([1.5, 1.5, 1.5], dtype=np.float64)
    acc_lim = np.array([3.0, 3.0, 3.0], dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(vel_lim, -vel_lim),
            component_acceleration=(acc_lim, -acc_lim),
        ),
    )
    constraints = instance.generate_constraints(limits)

    # 4) Solve TOPP2-RA with rest-to-rest boundary conditions a(0) = 0, a(1) = 0.
    problem = copp.solver.topp2_ra.Problem(
        (instance, constraints),
        idx_s_interval=(0, n - 1),
        a_boundary=(0.0, 0.0),
    )
    options = copp.solver.topp2_ra.Options()
    a_profile = copp.solver.topp2_ra.solve(problem, options)

    # 5) Convert a(s) -> t(s) -> s(t) on a uniform time grid and evaluate q(s(t)).
    t_final, t_s = copp.interpolation.s_to_t_topp2(s, a_profile, 0.0)
    s_t = copp.interpolation.t_to_s_topp2_uniform(
        s,
        a_profile,
        t_s,
        dt,
        t0=0.0,
        include_final=True,
    )
    q_t = path.evaluate_q(s_t).q
    exceed_1st, exceed_2nd = constraints.exceed_topp2(a_profile)

    # 6) Print summary.
    print("TOPP2-RA pure-NumPy quickstart done.")
    print(f"dim = {dim}, N = {n}")
    print(f"t_final = {t_final:.6f} s")
    print(f"a_profile.len() = {len(a_profile)}")
    print(f"s(t) samples = {len(s_t)}, q(s(t)).shape = {q_t.shape}")
    print(f"max constraint exceed = ({exceed_1st:.3e}, {exceed_2nd:.3e})")


if __name__ == "__main__":
    main()
