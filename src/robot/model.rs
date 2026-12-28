//! The robot model: the configuration space and the dynamics.

use super::instance::{PathInstance, PathSource, RobotRef};
use crate::diag::{CoppError, RobotDynamicsError};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Inverse dynamics of a robot: the joint torques needed for a motion.
///
/// A robot without dynamics has no joint torques: torque limits and torque
/// objectives return an error on it. Implement this trait to plan with the
/// torques of a real robot, and attach it with [`Robot::with_dynamics`];
/// attach [`PointMass`] when the torque is the acceleration,
/// $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$.
///
/// The library calls the dynamics only when it compiles torque limits on
/// stations and when it builds a COPP problem, for the torque coefficients;
/// never inside a solver.
pub trait Dynamics: Send + Sync {
    /// Number of joints; must equal the dimension of the robot.
    fn dim(&self) -> usize;

    /// Evaluate the inverse dynamics.
    ///
    /// $$
    /// \boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q}) \ddot{\boldsymbol{q}} +
    /// \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}}) \dot{\boldsymbol{q}} +
    /// \boldsymbol{g}(\boldsymbol{q}) +
    /// \boldsymbol{f}(\boldsymbol{q}, \operatorname{sgn}(\dot{\boldsymbol{q}}))
    /// $$
    ///
    /// For a robot with `dim` joints:
    /// - `q`, `dq`, `ddq`: joint positions, velocities, and accelerations,
    ///   `dim` each.
    /// - `tau`: output torques or forces, `dim` entries.
    /// - $\boldsymbol{M}(\boldsymbol{q})$ is the inertia matrix.
    /// - $\boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}})$ is the Coriolis
    ///   and centrifugal matrix. It must satisfy
    ///   $\boldsymbol{C}(\boldsymbol{q}, \lambda \dot{\boldsymbol{q}}) = \lambda \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}})$
    ///   for any scalar $\lambda$.
    /// - $\boldsymbol{g}(\boldsymbol{q})$ is the gravity term.
    /// - $\boldsymbol{f}(\boldsymbol{q}, \operatorname{sgn}(\dot{\boldsymbol{q}}))$
    ///   is the friction, with the sign taken element-wise.
    ///
    /// **Friction:** only Coulomb friction, or no friction
    /// ($\boldsymbol{f} = \boldsymbol{0}$), is supported. Coulomb friction may
    /// depend on the joint positions and on the direction of each joint
    /// velocity, but not on the size of the velocity, and it is zero for a
    /// joint whose velocity is zero. It may be asymmetric: for example $f_i$ is
    /// $f_i^{+}(\boldsymbol{q})$, $-f_i^{-}(\boldsymbol{q})$, or $0$ when
    /// $\dot{q}_i > 0$, $\dot{q}_i < 0$, or $\dot{q}_i = 0$, respectively,
    /// where the magnitudes $f_i^{+}$ and $f_i^{-}$ of the two directions may
    /// differ. Viscous friction, such as $\boldsymbol{D} \dot{\boldsymbol{q}}$,
    /// and any other friction that changes with the size of the velocity are
    /// not supported: the library does not detect them, and torque limits and
    /// torque objectives then use wrong torques.
    ///
    /// **Important:** the sign function must map zero and near-zero velocities
    /// to `0`, not to `+1` or `-1`; a recommended convention treats
    /// `abs(dq[i]) <= 1e-16` as zero. The library separates
    /// $\boldsymbol{M}(\boldsymbol{q}) \boldsymbol{q}^{\prime}$ and
    /// $\boldsymbol{g}(\boldsymbol{q})$ by queries with `dq = 0`, while the
    /// constant term of the torque keeps the friction along the path direction,
    /// $\boldsymbol{f}(\boldsymbol{q}, \operatorname{sgn}(\boldsymbol{q}^{\prime}))$,
    /// so the breakaway friction stays bounded at rest.
    ///
    /// On success, write every entry of `tau` and return `Ok(())`; `tau` may
    /// hold old values on entry. If the state cannot be evaluated, return
    /// `Err(RobotDynamicsError::new(message))` or `Err(message.into())` with a
    /// user-facing reason.
    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError>;
}

impl<T: Dynamics + ?Sized> Dynamics for Arc<T> {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        (**self).inverse_dynamics(q, dq, ddq, tau)
    }
}

impl<T: Dynamics + ?Sized> Dynamics for Box<T> {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        (**self).inverse_dynamics(q, dq, ddq, tau)
    }
}

/// Dynamics of a unit point mass per coordinate,
/// $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$.
///
/// Torque limits and torque objectives need dynamics. Attach these with
/// [`Robot::with_dynamics`] when the torque of each coordinate is its
/// acceleration, for example to bound the accelerations with a torque limit,
/// or to penalize them with a torque objective.
///
/// ```
/// use copp::robot::{PointMass, Robot};
///
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
/// assert_eq!(robot.dim(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointMass {
    dim: usize,
}

impl PointMass {
    /// Point masses for `dim` coordinates.
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl Dynamics for PointMass {
    fn dim(&self) -> usize {
        self.dim
    }

    fn inverse_dynamics(
        &self,
        _q: &[f64],
        _dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        tau.copy_from_slice(ddq);
        Ok(())
    }
}

/// Handle of a space of a robot.
///
/// Every robot has the configuration space, returned by [`Robot::config`]: the
/// coordinates the robot drives, such as joints or machine axes, along which
/// the path is planned. Limits name the space they bound, and a path is given
/// in a space.
///
/// A handle is a small copyable value. It is valid only with the robot that
/// created it; using it with another robot is an error. It stays valid when the
/// robot changes later, for example through [`Robot::with_dynamics`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Space {
    robot: u64,
    index: usize,
    components: usize,
}

impl Space {
    // Position in the robot's list of spaces; `0` is the configuration space.
    pub(crate) fn index(self) -> usize {
        self.index
    }

    // Number of components of the velocity in the space.
    pub(crate) fn components(self) -> usize {
        self.components
    }

    // The parts of the handle, for a binding that stores them: the id of the
    // robot, the index, and the number of components.
    #[cfg(any(feature = "c", feature = "cpp"))]
    pub(crate) fn to_parts(self) -> (u64, usize, usize) {
        (self.robot, self.index, self.components)
    }

    // The handle with the parts that `to_parts` gave.
    #[cfg(any(feature = "c", feature = "cpp"))]
    pub(crate) fn from_parts(robot: u64, index: usize, components: usize) -> Self {
        Self {
            robot,
            index,
            components,
        }
    }

    // Check that `space` belongs to the same robot.
    pub(crate) fn check_same_robot(self, space: Space, caller: &str) -> Result<(), CoppError> {
        if space.robot == self.robot {
            Ok(())
        } else {
            Err(CoppError::InvalidInput(
                caller.into(),
                "the space handle belongs to another robot".into(),
            ))
        }
    }
}

static NEXT_ROBOT_ID: AtomicU64 = AtomicU64::new(1);

/// A robot model: its configuration space and its dynamics.
///
/// The model describes the machine; a path describes where it goes, and
/// limits describe how fast it may move.
///
/// - [`Robot::new`] creates a robot with `dim` coordinates and no dynamics.
///   Torque limits and torque objectives need dynamics: attach them with
///   [`Robot::with_dynamics`], [`PointMass`] for
///   $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$.
/// - [`Robot::track`] puts a path on a grid of stations and returns a
///   [`PathInstance`](super::instance::PathInstance). The instance borrows the
///   robot, so the robot cannot change while an instance exists.
/// - A [`LimitSet`](super::limit_set::LimitSet) holds the limits, each in one
///   space of the robot, and serves any number of paths of this robot.
///   [`PathInstance::generate_constraints`](super::instance::PathInstance::generate_constraints)
///   turns it into the constraint rows of a path, which the solvers read.
///
/// A robot is never copied: it does not implement `Clone`, and path instances
/// borrow it.
pub struct Robot {
    id: u64,
    dim: usize,
    dynamics: Option<Box<dyn Dynamics>>,
}

impl fmt::Debug for Robot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Robot")
            .field("dim", &self.dim)
            .field("dynamics", &self.dynamics.as_ref().map_or("none", |_| "attached"))
            .finish_non_exhaustive()
    }
}

impl Robot {
    /// Create a robot with `dim` coordinates and no dynamics.
    ///
    /// # Errors
    /// Returns an error when `dim` is zero.
    pub fn new(dim: usize) -> Result<Self, CoppError> {
        if dim == 0 {
            return Err(CoppError::InvalidInput(
                "Robot::new".into(),
                "a robot needs at least one coordinate".into(),
            ));
        }
        Ok(Self {
            id: NEXT_ROBOT_ID.fetch_add(1, Ordering::Relaxed),
            dim,
            dynamics: None,
        })
    }

    /// Replace the dynamics of the robot.
    ///
    /// The robot moves into this method and comes back with the dynamics
    /// attached; nothing is copied.
    ///
    /// # Errors
    /// Returns an error when `dynamics.dim()` differs from the dimension of
    /// the robot.
    pub fn with_dynamics(mut self, dynamics: impl Dynamics + 'static) -> Result<Self, CoppError> {
        let dim = {
            dynamics.dim()
        };
        if dim != self.dim {
            return Err(CoppError::InvalidInput(
                "Robot::with_dynamics".into(),
                format!("the dynamics have {dim} joints, but the robot has {}", self.dim),
            ));
        }
        self.dynamics = Some(Box::new(dynamics));
        Ok(self)
    }

    /// Number of coordinates of the configuration space.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The configuration space: the coordinates the robot drives.
    pub fn config(&self) -> Space {
        self.space(0)
    }

    /// Put a path on the stations `s`.
    ///
    /// `source` gives the path in `space`: a continuous [`Path`](crate::path::Path),
    /// shared through an `Arc` or moved in, or
    /// [`PathDerivatives`](crate::path::PathDerivatives) computed elsewhere, with
    /// one column per station. A continuous path is evaluated up to second
    /// order here, and up to third order when a jerk limit first needs it.
    /// Third derivatives given in `source` are kept.
    ///
    /// The returned instance borrows the robot. It holds no limits:
    /// [`PathInstance::generate_constraints`](super::instance::PathInstance::generate_constraints)
    /// turns a [`LimitSet`](super::limit_set::LimitSet) into constraint rows on
    /// its stations.
    ///
    /// # Errors
    /// Returns an error when `space` belongs to another robot, `s` is empty or
    /// not strictly increasing, the path does not cover `s` or has the wrong
    /// dimension, or path evaluation fails.
    pub fn track(
        &self,
        space: Space,
        source: impl Into<PathSource>,
        s: &[f64],
    ) -> Result<PathInstance<'_>, CoppError> {
        PathInstance::new(RobotRef::Borrowed(self), space, source.into(), s)
    }

    // `track` for a binding: the instance shares the robot instead of
    // borrowing it, so it has no lifetime.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
    pub(crate) fn track_shared(
        self: &Arc<Self>,
        space: Space,
        source: PathSource,
        s: &[f64],
    ) -> Result<PathInstance<'static>, CoppError> {
        PathInstance::new(RobotRef::Shared(Arc::clone(self)), space, source, s)
    }

    pub(crate) fn check_space(&self, space: Space, caller: &str) -> Result<(), CoppError> {
        self.config().check_same_robot(space, caller)
    }

    // Number of coordinates of `space`.
    pub(crate) fn space_dim(&self, space: Space) -> usize {
        debug_assert_eq!(space.robot, self.id);
        self.dim
    }

    // Handle of the space at `index` of this robot.
    pub(crate) fn space(&self, index: usize) -> Space {
        let components = self.dim;
        Space {
            robot: self.id,
            index,
            components,
        }
    }

    // Whether the robot has dynamics, and with them joint torques.
    pub(crate) fn has_dynamics(&self) -> bool {
        self.dynamics.is_some()
    }

    // Evaluate the dynamics. Callers check `has_dynamics` first, with an error
    // that names their use; without dynamics this is an error too.
    pub(crate) fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        match &self.dynamics {
            Some(dynamics) => {
                dynamics.inverse_dynamics(q, dq, ddq, tau)
            }
            None => Err(RobotDynamicsError::new("the robot has no dynamics")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Wrong;

    impl Dynamics for Wrong {
        fn dim(&self) -> usize {
            3
        }

        fn inverse_dynamics(
            &self,
            _q: &[f64],
            _dq: &[f64],
            ddq: &[f64],
            tau: &mut [f64],
        ) -> Result<(), RobotDynamicsError> {
            tau.copy_from_slice(ddq);
            Ok(())
        }
    }

    #[test]
    fn point_masses_give_the_acceleration() -> Result<(), CoppError> {
        assert!(Robot::new(2)?.with_dynamics(PointMass::new(3)).is_err());
        let plain = Robot::new(2)?;
        let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
        assert!(!plain.has_dynamics() && robot.has_dynamics());
        let (q, dq, ddq, mut tau) = ([1.0, 2.0], [3.0, 4.0], [5.0, -6.0], [0.0; 2]);
        robot.inverse_dynamics(&q, &dq, &ddq, &mut tau)?;
        assert_eq!(tau, ddq);
        assert!(plain.inverse_dynamics(&q, &dq, &ddq, &mut tau).is_err());
        Ok(())
    }

    #[test]
    fn robots_check_dimensions_and_space_handles() -> Result<(), CoppError> {
        assert!(Robot::new(0).is_err());
        assert!(Robot::new(2)?.with_dynamics(Wrong).is_err());
        let a = Robot::new(3)?.with_dynamics(Wrong)?;
        let b = Robot::new(3)?;
        assert_ne!(a.config(), b.config());
        let path = crate::path::Path::from_parametric(
            |s: crate::path::Jet3| vec![s, s * 2.0, s * 3.0],
            0.0,
            1.0,
        )?;
        assert!(b.track(a.config(), path, &[0.0, 0.5, 1.0]).is_err());
        Ok(())
    }
}
