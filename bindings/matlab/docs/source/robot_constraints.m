%% Robot and Constraints
% Solver problems read constraint rows on a grid of stations
% \(s_1 < s_2 < \dots < s_N\): inequalities in the squared parameter speed
% \(a = (\mathrm{d}s/\mathrm{d}t)^2\), the parameter acceleration
% \(b = \mathrm{d}^2 s/\mathrm{d}t^2\), and, for third-order models,
% \(c = \mathrm{d}b/\mathrm{d}s\). Four classes take part:
%
% * |copp.Robot| - the robot model: the number of joints and the inverse
%   dynamics.
% * |copp.LimitSet| - the limits of one robot. One limit set serves any
%   number of paths.
% * |copp.PathInstance| - a path of a robot on a station grid. It does
%   not change after |track| returns it.
% * |copp.Constraints| - the constraint rows that the solvers read,
%   generated from a limit set on a path instance or written by hand.
%
% The usual workflow is to create a robot model and a limit set, track a path
% to get a path instance, generate its constraints, and build a solver problem
% on |{instance, constraints}|.
%
% Public MATLAB station indices are 1-based. The MEX layer converts them to the
% 0-based indices of the native library.

%% Matrix convention
% Joint vectors, such as per-joint limit values, are \(\mathrm{dim} \times 1\)
% columns. Sampled path data are \(\mathrm{dim} \times N\) matrices with one
% column per station: column \(k\) belongs to station \(s_k\).
%
% One-dimensional station/profile vectors such as \(s\) may be \(1 \times N\) or
% \(N \times 1\) on input. Station queries and solver and interpolation profile
% outputs are returned as \(N \times 1\) columns.
%
% Rows written by hand do not use \(\mathrm{dim}\) rows. They use
% \(R \times N\) matrices, where \(R\) is the number of inequality rows per
% station. For example, \(\mathrm{zeros}(2,N)\) adds two rows at each of the
% \(N\) stations.

%% Robot model and kinematic limits
% |copp.Robot(dim)| creates a robot model with \(\mathrm{dim}\) joints.
% |copp.LimitSet(robot)| creates an empty limit set, and
% |add_kinematic(space, limits)| adds |copp.KinematicLimits| on a space.
% The MATLAB API supports the configuration space |robot.config()|, whose
% components are the joint positions \(q\). Each builder method bounds every
% joint \(i\):
%
% * |with_component_velocity(max, min)|:
%   \(\mathrm{min}_i \le \mathrm{d}q_i/\mathrm{d}t \le \mathrm{max}_i\);
% * |with_component_acceleration(max, min)|:
%   \(\mathrm{min}_i \le \mathrm{d}^2 q_i/\mathrm{d}t^2 \le \mathrm{max}_i\);
% * |with_component_jerk(max, min)|:
%   \(\mathrm{min}_i \le \mathrm{d}^3 q_i/\mathrm{d}t^3 \le \mathrm{max}_i\).
%
% A scalar side holds for every joint, and a vector side gives one value per
% joint. The upper side must be positive and the lower side negative; an
% infinite value sets no limit. |add_kinematic| checks the values at once.

robot = copp.Robot(1);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(1, -1) ...
    .with_component_acceleration(1, -1));

fprintf("Robot model: dim=%d, limit set empty: %d\n", robot.dim, limits.is_empty);

%% Track a path and generate its constraints
% |track(space, path, s)| pairs the robot with a path on the stations \(s\)
% and returns a |copp.PathInstance|. The path is a |copp.Path| or a
% struct of derivatives with respect to \(s\): fields |q|, |dq|, |ddq|, and
% optionally |dddq|, each \(\mathrm{dim} \times N\).
% |instance.generate_constraints(limits)| turns the limits into constraint
% rows on every station and returns them as a |copp.Constraints|.
%
% This example uses \(q(s)=s\) in one dimension. With
% \(\mathrm{d}q/\mathrm{d}t = q'(s)\sqrt{a}\) and \(q'(s) = 1\), the velocity
% limit \(-1 \le \mathrm{d}q/\mathrm{d}t \le 1\) becomes the first-order row
% \(a \le 1\), which |amax_values| reports.

n = 7;
s = linspace(0.0, 1.0, n).';
derivatives = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));
instance = robot.track(robot.config(), derivatives, s);
constraints = instance.generate_constraints(limits);

fprintf("Path instance: dim=%d, len=%d, idx_s_start=%d\n", ...
    instance.dim, instance.len, instance.idx_s_start);
fprintf("Constraints: len=%d, idx_s_range=[%d, %d]\n", ...
    constraints.len, constraints.idx_s_range(1), constraints.idx_s_range(2));
disp(table(constraints.s_values(), constraints.amax_values(), ...
    'VariableNames', {'s', 'amax'}))

%% Track a copp.Path
% A |copp.Path| gives the derivatives on the stations, and
% |PathInstance.eval| evaluates it anywhere in its range. Jerk limits need
% third derivatives: a |Path| that has them, or a |dddq| field.
% |copp.SignedBound.symmetric(L)| bounds \(-L \le x \le L\).

path = copp.Path.from_parametric(@(u) [sin(u); cos(2*u)], s_range=[0, 1]);
cleanup_path = onCleanup(@() path.release());

robot3 = copp.Robot(path.dim);
limits3 = copp.LimitSet(robot3);
limits3.add_kinematic(robot3.config(), copp.KinematicLimits() ...
    .with_component_velocity(copp.SignedBound.symmetric(100)) ...
    .with_component_acceleration(copp.SignedBound.symmetric(100)) ...
    .with_component_jerk(copp.SignedBound.symmetric(100)));
instance3 = robot3.track(robot3.config(), path, s);
constraints3 = instance3.generate_constraints(limits3);

samples = instance3.eval(robot3.config(), [0.25, 0.5]);
fprintf("Third-order path instance: dim=%d, len=%d, eval q shape: %d x %d\n", ...
    instance3.dim, instance3.len, size(samples.q, 1), size(samples.q, 2));

%% Limits on one path and bounds that vary with s
% A limit set serves every path that it is used on. For limits that hold on
% one path only, put them in a second limit set and add its rows with
% |constraints.add_limits(limits, instance)|. Each side of a limit is a
% |copp.Bound|:
%
% * |copp.Bound(v)| - a constant, or one value per joint;
% * |copp.Bound.piecewise(breaks, values)| - |values(j)| on
%   \(\mathrm{breaks}(j) \le s \le \mathrm{breaks}(j+1)\); at an interior
%   break the stricter neighboring value holds;
% * |copp.Bound.from_function(f)| - any function |v = f(s)| with one value
%   per joint, called for each station;
% * |copp.Bound.per_station(M)| - |M(i, j)| for joint \(i\) at station
%   \(j\) of a path instance, one column per station.
%
% A station outside the breaks of a piecewise bound is an error. Below, the
% velocity of the one-joint path is limited to
% \(-0.5 \le \mathrm{d}q/\mathrm{d}t \le 0.5\) on \(0.5 \le s \le 2\), which
% lowers the first-order row there to \(a \le 0.25\); the breaks also cover
% the stations that a later batch adds. The acceleration bound of the
% third-order path tightens toward its end.

vmax = copp.Bound.piecewise([0, 0.5, 2], [Inf, 0.5]);
vmin = copp.Bound.piecewise([0, 0.5, 2], [-Inf, -0.5]);
slow = copp.LimitSet(robot);
slow.add_kinematic(robot.config(), ...
    copp.KinematicLimits().with_component_velocity(vmax, vmin));
constraints.add_limits(slow, instance);
disp(table(constraints.s_values(), constraints.amax_values(), ...
    'VariableNames', {'s', 'amax'}))

accel_max = copp.Bound.from_function(@(u) 100 * (1 - 0.5 * u) * ones(2, 1));
tightening = copp.LimitSet(robot3);
tightening.add_kinematic(robot3.config(), ...
    copp.KinematicLimits().with_component_acceleration(accel_max, -100));
constraints3.add_limits(tightening, instance3);

%% A limit set belongs to one robot
% A limit set holds no path, so it can change at any time; constraints that
% were generated before keep their rows. Generate the constraints again to
% use the changed limits. A limit set serves only the paths of its robot: the
% path instance of another robot raises an error.

other_robot = copp.Robot(1);
other_instance = other_robot.track(other_robot.config(), derivatives, s);
try
    other_instance.generate_constraints(limits);
catch err
    fprintf("Limit set of another robot: %s\n", err.identifier);
end

%% Torque limits and inverse dynamics
% Torque limits \(\mathrm{min}_i \le \tau_i \le \mathrm{max}_i\) use the inverse
% dynamics of the robot model; |add_dynamic(limits)| adds them to a limit set.
% A robot without inverse dynamics has no joint torques, and generating the
% rows of a torque limit on it raises an error. The constructor option
% |InverseDynamics=copp.PointMass(dim)| gives a unit point mass per joint,
% \(\tau = \mathrm{d}^2 q/\mathrm{d}t^2\), and |InverseDynamics=F| uses
% |tau = F(q, dq, ddq)|. |F| is called
% pointwise, not batched: the joint positions |q|, velocities
% \(\mathrm{d}q/\mathrm{d}t\), and accelerations
% \(\mathrm{d}^2 q/\mathrm{d}t^2\), and the returned torques, are
% \(\mathrm{dim} \times 1\) columns. The dynamics are fixed for the life of the
% robot model. An error raised in |F| stops the calling operation with the
% identifier and message of that error.
%
% |F| must return the torques in the form
% |tau = M(q)*ddq + C(q, dq)*dq + g(q) + f(q, sign(dq))|. The friction |f| may
% only be Coulomb friction, whose size may differ between the two directions
% of motion, or no friction. Viscous friction, such as |D*dq|, is not
% supported. |help copp.Robot| states the full rules. The robot below has
% a Coulomb friction of 0.06 forward and 0.04 backward that is zero at rest.

friction = @(dq) 0.06*(dq > 1e-16) - 0.04*(dq < -1e-16);
robot_dyn = copp.Robot(1, InverseDynamics=@(q, dq, ddq) ddq + friction(dq) + 0.0*q);
limits_dyn = copp.LimitSet(robot_dyn);
limits_dyn.add_dynamic(copp.TorqueLimits().with_torque(10, -10));
instance_dyn = robot_dyn.track(robot_dyn.config(), derivatives, s);
constraints_dyn = instance_dyn.generate_constraints(limits_dyn);

fprintf("Torque limits compiled on %d stations.\n", constraints_dyn.len);

%% Auditing profiles against constraints
% |exceed_topp2(a)| and |exceed_topp3(a, b)| (or |exceed_topp3(profile)|)
% evaluate a candidate profile against the stored rows and return the
% maximum violation of each constraint order. Values \(\le 0\) mean that order
% is satisfied, positive values are violations, and |NaN| means the station
% range is not stored, the vector lengths disagree, or a |Profile3rd| holds
% non-finite values. TOPP2 reconstructs \(b\) from \(a\); the TOPP3
% third-order term uses the original nonlinear rows with the factor
% \(\sqrt{a}\) and skips the stationary blocks given by |num_stationary|. Both
% are methods of |Constraints| and accept a 1-based |idx_s_start|.

[e1_topp2, e2_topp2] = constraints.exceed_topp2(0.25 * ones(n, 1));
[e1_topp3, e2_topp3, e3_topp3] = constraints3.exceed_topp3(0.1 * ones(n, 1), zeros(n, 1));
fprintf("TOPP2 exceed: %.3g / %.3g, TOPP3 exceed: %.3g / %.3g / %.3g\n", ...
    e1_topp2, e2_topp2, e1_topp3, e2_topp3, e3_topp3);

%% Online planning in batches
% Receding-horizon code adds stations at the end and removes solved stations
% at the front. Track each new batch of stations as a path instance whose
% option |idx_s_start| continues right after the last station of the
% constraints, and add its rows with |add_limits|; the stations must also
% continue after the last \(s\). |pop_front_n(n)| removes the first \(n\)
% stations. The remaining stations keep their global indices, so
% |idx_s_range(1)| grows. Problems read the rows when they are solved, so
% rebuild a Problem after changing its rows.

s_next = 1 + (1:3).' / 6;
next = robot.track(robot.config(), ...
    struct('q', s_next.', 'dq', ones(1, 3), 'ddq', zeros(1, 3)), s_next, ...
    idx_s_start=constraints.idx_s_range(2) + 1);
constraints.add_limits(limits, next);
constraints.add_limits(slow, next);
constraints.pop_front_n(2);
fprintf("After add_limits and pop_front_n: len=%d, idx_s_range=[%d, %d]\n", ...
    constraints.len, constraints.idx_s_range(1), constraints.idx_s_range(2));

%% Path regularity
% A problem given the path instance checks before solving that the path is
% regular, with the tolerance |path_regularity_tol| that the |track| option of
% the same name sets; |Inf| skips the check. The |path_regularity_tol| option
% of a solver |Problem| replaces that tolerance for one problem.
% |check_path_regularity(idx_s_start, idx_s_final)| runs the check on a station
% range and raises an error when it fails. Problems given only a
% |Constraints| object have no path to check.

fprintf("path_regularity_tol=%.3g\n", instance.path_regularity_tol);
first = instance.idx_s_start;
last = first + instance.len - 1;
instance.check_path_regularity(first, last);
fprintf("The path is regular on stations %d to %d.\n", first, last);

%% Constraint rows written by hand
% |copp.Constraints| also holds stations and rows written by hand, for
% advanced users who already have inequality rows in path-domain form. The
% rows of a station are:
%
% First order:
%
% $$ a \le a_{\max}. $$
%
% Second order, with \(A\), \(B\), and \(h\) given by |acc_a|, |acc_b|, and
% |acc_max|:
%
% $$ A a + B b \le h. $$
%
% Third order, with \(A\) through \(D\) given by |jerk_a| through |jerk_d| and
% \(h\) by |jerk_max|:
%
% $$ \sqrt{a}\,(A a + B b + C c + D) \le h. $$
%
% Negate a row to write a lower bound. Append stations with |append_s|, then add
% rows over stored stations. A row or column vector gives one value per
% station. Each column of an \(R \times N\) matrix gives the values for one
% station. The second-order call adds the two rows \(b \le 1\) and
% \(-b \le 1\) at every station. Pass the object to a problem in place of
% |{instance, constraints}|.

rows = copp.Constraints();
rows.append_s(s);
rows.add_raw_constraint_1st(ones(n, 1));
rows.add_raw_constraint_2nd(zeros(2, n), [ones(1, n); -ones(1, n)], ones(2, n));

a_rows = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(rows));
fprintf("TOPP2-RA on hand-written rows: max(a)=%.6f\n", max(a_rows));

%% Rows written by hand on generated rows
% The |add_raw_constraint_*| methods also add rows to generated constraints,
% over the stations that they store. For torque objectives in COPP2 and COPP3
% problems, use |{instance, constraints}| or pass |torque_coefficients|
% alongside the constraints.

constraints_dyn.add_raw_constraint_1st(0.5 * ones(1, n));
fprintf("Generated and hand-written rows: len=%d, amax(1)=%.3g\n", ...
    constraints_dyn.len, constraints_dyn.amax_values(1, 1));

%% Sliding windows over Constraints
% |pop_front_n| and |pop_back_n| remove stations from either end;
% |pop_front_until(k)| keeps the stations with index \(\ge k\), and
% |pop_back_until(k)| keeps the stations with index \(< k\). |clear()| removes
% every station and row. With |keep_idx_s=true| the next appended station
% takes the global index of the current first station; with
% |keep_idx_s=false| (the default) the indices restart at 1.

rows.pop_front_n(1);
rows.pop_back_until(6);
fprintf("After pop_front_n and pop_back_until: idx_s_range=[%d, %d]\n", ...
    rows.idx_s_range(1), rows.idx_s_range(2));
rows.clear(keep_idx_s=true);
rows.append_s([0.0, 0.5, 1.0]);
fprintf("After clear(keep_idx_s=true) and append_s: idx_s_range=[%d, %d]\n", ...
    rows.idx_s_range(1), rows.idx_s_range(2));

%% Practical checklist
% Before constructing a solver Problem:
%
% # Create a robot model and a limit set with its limits.
% # Track the path on a strictly increasing station grid. A struct of
%   derivatives needs |q|, |dq|, and |ddq|, and also |dddq| for jerk limits.
% # Generate the constraints with |instance.generate_constraints(limits)|.
%   Add the limits of one path with |add_limits|, or rows by hand with the
%   |add_raw_constraint_*| methods.
% # Pass |{instance, constraints}| to the problem. You can omit the instance
%   if no objective uses torque or if you supply |torque_coefficients| to a
%   problem that accepts them.
% # Use 1-based |idx_s_interval| or |idx_s_start| values in MATLAB.
% # Rebuild Problem objects after changing their rows.
