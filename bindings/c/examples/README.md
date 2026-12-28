# COPP C Examples

These examples mirror the open-source algorithm examples in the repository where the C ABI currently exposes the same solver. They use the same analytic Lissajous path, `N = 1001` station grid, symmetric axis limits `[-1, 1]`, solver objectives, and TOPP3/COPP3 setup flow. Each example creates a robot model, puts the limits in a limit set, tracks the path on the stations to get a path instance, turns the limits into constraint rows on these stations, and solves a problem that reads the instance and the rows. The TOPP3/COPP3 examples solve by sequential convex programming (SCP) with the SCP solver `CoppScpSolver` and its solves `copp_scp_solver_topp3_lp`, `copp_scp_solver_topp3_socp`, and `copp_scp_solver_copp3_socp`: the first solve computes a reference profile with TOPP2-RA and makes the jerk rows linear around it. With `amax_substitute` set in `CoppScpOptions`, the reference also bounds `a[k]` instead of the first-order bound `amax[k]` of the rows; the rows themselves do not change. Set `max_iterations` to repeat the solve around its own result.

The solver examples give the path through callbacks so that their output can match the Rust examples exactly; the Rust examples build the same path with `Path::from_parametric`. If your path is available as a scalar formula, `copp_path_from_parametric` lets you write `q(s)` with `CoppJet3` helpers and have COPP propagate derivatives up to third order. If your path is available as waypoints, use `copp_path_from_waypoints_interpolating` (`copp_path_from_waypoints` is an equivalent alias); COPP will build a spline path through every waypoint and the same `copp_robot_track_path` call used in these examples will evaluate the required derivatives of that spline at the stations. If the waypoints only need to be followed within a per-axis tolerance, `copp_path_from_waypoints_fitting` builds a smoother tolerance-bounded fit instead. Both waypoint constructors are currently unstable.

Minimal waypoint construction:

```c
double waypoints[dim * num_waypoints]; /* column-major: row + col * dim */
struct CoppPathOptions path_options;
struct CoppPath *path = NULL;

copp_path_default_options(0.0, 1.0, &path_options);
/* path_options.order defaults to 5; override it if your application needs a different odd spline order. */
copp_path_from_waypoints(
    COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(waypoints, dim, num_waypoints),
    path_options,
    &path);
```

| C example | Demonstrates |
| --- | --- |
| `solvers/topp2_ra.c` | TOPP2 reachability analysis and `a(s) -> t(s) -> s(t)` interpolation |
| `solvers/reach_set2.c` | Second-order reachable interval construction |
| `solvers/copp2_socp.c` | COPP2 SOCP with Clarabel options |
| `solvers/topp3_lp.c` | TOPP3 LP by SCP with Clarabel options |
| `solvers/topp3_socp.c` | TOPP3 SOCP by SCP with Clarabel options |
| `solvers/copp3_socp.c` | COPP3 SOCP by SCP with time plus thermal-energy objectives |

Algorithms not listed in the open-source availability table in the [COPP repository README](https://github.com/COPP-PRO/copp#readme) are not documented here as public C examples.
