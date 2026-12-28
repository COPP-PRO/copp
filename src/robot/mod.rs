//! Robot models, paths, and limits: from how fast a robot may move to the
//! constraint rows that the solvers read.
//!
//! Three objects describe what to plan:
//!
//! - [`Robot`] is the model: its configuration space and its [`Dynamics`].
//!   Torque limits and torque objectives need dynamics, attached with
//!   [`Robot::with_dynamics`]; [`PointMass`] gives
//!   $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$.
//! - [`PathInstance`] is one path of the robot on a grid of stations, created
//!   by [`Robot::track`]. It holds the path derivatives at the stations, and
//!   no limits.
//! - [`LimitSet`] holds limits in physical terms: [`KinematicLimits`] on
//!   velocities, accelerations, and jerks, and [`TorqueLimits`] on torques. It
//!   knows no path, so one set serves any number of paths of the robot.
//!
//! A station is a value of the path parameter $s$ at which the limits are
//! enforced. With more stations, the limits are also met more closely between
//! them, and the solve takes longer.
//!
//! [`PathInstance::generate_constraints`] turns a limit set into the constraint
//! rows of a path, a [`Constraints`](crate::constraints::Constraints): the
//! inequalities that the limits give at the stations. A solver problem reads the
//! path and its rows as a pair. Its solution is $a = \dot{s}^2$ at every station,
//! from which follow the times and the joint positions:
//!
//! ```
//! use copp::InterpolationMode;
//! use copp::path::{Jet3, Path};
//! use copp::robot::{KinematicLimits, LimitSet, Robot};
//! use copp::solver::topp2_ra::{
//!     ReachSet2OptionsBuilder, Topp2ProblemBuilder, s_to_t_topp2, t_to_s_topp2, topp2_ra,
//! };
//!
//! # fn main() -> Result<(), copp::diag::CoppError> {
//! // A path of two joints on 101 stations.
//! let robot = Robot::new(2)?;
//! let path = Path::from_parametric(|s: Jet3| vec![s.sin(), s.cos()], 0.0, 1.0)?;
//! let s: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
//! let instance = robot.track(robot.config(), path, &s)?;
//!
//! // -1 <= dq_i/dt <= 1 and -2 <= d^2q_i/dt^2 <= 2.
//! let mut limits = LimitSet::new(&robot);
//! limits.add_kinematic(
//!     robot.config(),
//!     KinematicLimits::new()
//!         .with_component_velocity(1.0, -1.0)
//!         .with_component_acceleration(2.0, -2.0),
//! )?;
//! let constraints = instance.generate_constraints(&limits)?;
//!
//! // A time-optimal solve from rest to rest.
//! let problem =
//!     Topp2ProblemBuilder::new((&instance, &constraints), (0, s.len() - 1), (0.0, 0.0)).build()?;
//! let a = topp2_ra(&problem, &ReachSet2OptionsBuilder::new().build()?)?;
//!
//! // The time of each station, then the joint positions every 10 ms, one column
//! // per sample.
//! let (_, t_s) = s_to_t_topp2(&s, &a, 0.0)?;
//! let s_t = t_to_s_topp2(&s, &a, &t_s, InterpolationMode::UniformTimeGrid(0.0, 0.01, true))?;
//! let q = instance.eval(robot.config(), &s_t)?.q;
//! assert_eq!(q.shape(), (2, s_t.len()));
//! # Ok(())
//! # }
//! ```
//!
//! Each limit bounds every component at every station, for example
//! $v_i^{\min} \le \dot q_i \le v_i^{\max}$ for the velocity of joint $i$.
//! A bound is a constant, one value per component, a piecewise-constant
//! function of the path parameter $s$ ([`Piecewise`]), any function of $s$, or
//! one value per component and station; see [`Bound`]. Lengths and angles are in
//! the units of the path, and the limits set the unit of time: with a path in
//! radians and limits in rad/s, times are in seconds.
//!
//! [`Constraints::add_limits`](crate::constraints::Constraints::add_limits)
//! adds rows to existing constraints, as the example there shows:
//!
//! - on a part of the path, with a path instance on just these stations;
//! - on new stations after the last one, as online planning does. Each batch of
//!   stations is a path instance of its own and brings its own limits.
//!
//! [`PathInstance::with_idx_s_start`] says which stations an instance covers.
//!
//! A robot is never copied: path instances borrow it, so it cannot change
//! while an instance exists. The rows refer to neither the robot nor the path.

mod instance;
mod limit_set;
mod limits;
mod model;
#[cfg(test)]
pub(crate) mod test_models;

pub use instance::{PathInstance, PathSource};
pub use limit_set::LimitSet;
pub use limits::{Bound, KinematicLimits, Piecewise, SignedBound, TorqueLimits};
pub use model::{Dynamics, PointMass, Robot, Space};
