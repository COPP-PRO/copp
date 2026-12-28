//! Inputs shared by the problem builders: the constraint rows a problem reads,
//! and the torque coefficients that torque objectives need.

use crate::copp::constraints::Constraints;
use crate::diag::CoppError;
use nalgebra::DMatrix;
use std::borrow::Cow;

/// Torque coefficients on consecutive stations.
///
/// At station $s_k$ the joint torque is affine in $a_k = \dot{s}_k^2$ and
/// $b_k = \ddot{s}_k$:
///
/// $$
/// \boldsymbol{\tau}_k = \boldsymbol{A}_k a_k + \boldsymbol{B}_k b_k + \boldsymbol{G}_k.
/// $$
///
/// In [`a`](Self::a), [`b`](Self::b), and [`g`](Self::g), column `j` holds
/// $\boldsymbol{A}_k$, $\boldsymbol{B}_k$, and $\boldsymbol{G}_k$, where
/// `k = idx_s_start + j` is the station id.
///
/// COPP builders compute the coefficients from the robot dynamics when their
/// input has a [`PathInstance`](crate::robot::PathInstance). When the input is a
/// [`Constraints`] alone and an objective uses torque, pass the coefficients to
/// the builder's `with_torque_coefficients`, for example the ones
/// [`PathInstance::torque_coefficients`](crate::robot::PathInstance::torque_coefficients)
/// returns.
#[derive(Clone, Debug, PartialEq)]
pub struct TorqueCoefficients {
    idx_s_start: usize,
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    g: DMatrix<f64>,
}

impl TorqueCoefficients {
    /// Create coefficients for the stations `idx_s_start..idx_s_start + a.ncols()`.
    ///
    /// # Errors
    /// Returns an error when the three matrices differ in shape, have no rows, or
    /// hold a value that is not finite.
    pub fn new(
        idx_s_start: usize,
        a: DMatrix<f64>,
        b: DMatrix<f64>,
        g: DMatrix<f64>,
    ) -> Result<Self, CoppError> {
        const CALLER: &str = "TorqueCoefficients::new";
        if a.shape() != b.shape() || a.shape() != g.shape() || a.nrows() == 0 {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!(
                    "a, b and g must share one nonempty shape, got {:?}, {:?} and {:?}",
                    a.shape(),
                    b.shape(),
                    g.shape()
                ),
            ));
        }
        for (name, m) in [("a", &a), ("b", &b), ("g", &g)] {
            if let Some(idx) = m.iter().position(|v| !v.is_finite()) {
                return Err(CoppError::InvalidInput(
                    CALLER.into(),
                    format!(
                        "{name}[({}, {})] = {} must be finite",
                        idx % m.nrows(),
                        idx / m.nrows(),
                        m[idx]
                    ),
                ));
            }
        }
        if idx_s_start.checked_add(a.ncols()).is_none() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "station index range overflow".into(),
            ));
        }
        Ok(Self::from_parts(idx_s_start, a, b, g))
    }

    // Coefficients computed by the library; the shapes already agree.
    pub(crate) fn from_parts(
        idx_s_start: usize,
        a: DMatrix<f64>,
        b: DMatrix<f64>,
        g: DMatrix<f64>,
    ) -> Self {
        debug_assert!(a.shape() == b.shape() && a.shape() == g.shape());
        Self {
            idx_s_start,
            a,
            b,
            g,
        }
    }

    /// Station id of the first column.
    #[inline]
    pub fn idx_s_start(&self) -> usize {
        self.idx_s_start
    }

    /// Number of stations covered.
    #[inline]
    pub fn len(&self) -> usize {
        self.a.ncols()
    }

    /// Whether no station is covered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.a.ncols() == 0
    }

    /// Number of joints, the row count of each matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.a.nrows()
    }

    /// Coefficients $\boldsymbol{A}_k$ of $a_k$, one column per station.
    #[inline]
    pub fn a(&self) -> &DMatrix<f64> {
        &self.a
    }

    /// Coefficients $\boldsymbol{B}_k$ of $b_k$, one column per station.
    #[inline]
    pub fn b(&self) -> &DMatrix<f64> {
        &self.b
    }

    /// Constant terms $\boldsymbol{G}_k$, one column per station.
    #[inline]
    pub fn g(&self) -> &DMatrix<f64> {
        &self.g
    }

    // Whether the stations `[idx_s_start, idx_s_start + ncols)` are covered.
    pub(crate) fn covers(&self, idx_s_start: usize, ncols: usize) -> bool {
        idx_s_start >= self.idx_s_start
            && idx_s_start
                .checked_add(ncols)
                .is_some_and(|end| end <= self.idx_s_start + self.len())
    }

    // Copy the coefficients of `[idx_s_start, idx_s_start + ncols)`; solvers
    // scale them in place.
    #[allow(clippy::type_complexity)]
    pub(crate) fn columns(
        &self,
        idx_s_start: usize,
        ncols: usize,
    ) -> Result<(DMatrix<f64>, DMatrix<f64>, DMatrix<f64>), CoppError> {
        if !self.covers(idx_s_start, ncols) {
            return Err(CoppError::InvalidInput(
                "TorqueCoefficients".into(),
                format!(
                    "the torque coefficients cover stations [{}, {}), not [{idx_s_start}, {})",
                    self.idx_s_start,
                    self.idx_s_start + self.len(),
                    idx_s_start.saturating_add(ncols)
                ),
            ));
        }
        let offset = idx_s_start - self.idx_s_start;
        Ok((
            self.a.columns(offset, ncols).into_owned(),
            self.b.columns(offset, ncols).into_owned(),
            self.g.columns(offset, ncols).into_owned(),
        ))
    }

    // Torque `tau_k = A_k a_k + B_k b_k + G_k` along a profile that starts at
    // `start_idx_s`, one column per station.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python", test))]
    pub(crate) fn torque_with_ab(
        &self,
        a_profile: &[f64],
        b_profile: &[f64],
        start_idx_s: usize,
    ) -> Result<DMatrix<f64>, CoppError> {
        if a_profile.len() != b_profile.len() {
            return Err(crate::diag::ConstraintError::NoMatchDimensions.into());
        }
        if a_profile.is_empty() {
            return Ok(DMatrix::zeros(self.dim(), 0));
        }
        let (mut coeff_a, mut coeff_b, mut coeff_g) = self.columns(start_idx_s, a_profile.len())?;
        for (mut coeff_a_col, &a_curr) in coeff_a.column_iter_mut().zip(a_profile.iter()) {
            coeff_a_col.scale_mut(a_curr);
        }
        for (mut coeff_b_col, &b_curr) in coeff_b.column_iter_mut().zip(b_profile.iter()) {
            coeff_b_col.scale_mut(b_curr);
        }
        coeff_g += coeff_a;
        coeff_g += coeff_b;
        Ok(coeff_g)
    }

    // Number the stations from `idx_s_start` on.
    pub(crate) fn renumber(&mut self, idx_s_start: usize) {
        self.idx_s_start = idx_s_start;
    }
}

// What a builder may need besides the constraint rows: the path behind them
// (for the regularity check) and the robot dynamics (for torque coefficients).
pub(crate) trait PathModel {
    // Default tolerance of the path regularity check.
    fn path_regularity_tol(&self) -> f64;

    // Check that the path has the stations `[idx_s_start, idx_s_start + s_len)`
    // of `constraints`, at the same path parameters.
    fn check_stations(
        &self,
        caller: &str,
        constraints: &Constraints,
        idx_s_start: usize,
        s_len: usize,
    ) -> Result<(), CoppError>;

    // Check that the path can be time-parameterized on
    // `[idx_s_start, idx_s_start + s_len)`.
    fn check_path_regularity(
        &self,
        caller: &str,
        idx_s_start: usize,
        s_len: usize,
        order: u8,
        tol: f64,
    ) -> Result<(), CoppError>;

    // Number of joints of the dynamics; `None` when the robot has no dynamics.
    fn dynamics_dim(&self) -> Option<usize>;

    // Torque coefficients covering `[idx_s_start, idx_s_start + s_len)`,
    // borrowed when the path keeps them.
    fn torque_coefficients(
        &self,
        idx_s_start: usize,
        s_len: usize,
    ) -> Result<Cow<'_, TorqueCoefficients>, CoppError>;
}

/// Input of a problem builder: the constraint rows, and the path and robot
/// behind them when there are any.
///
/// Builders take `impl Into<ProblemInput>`. Pass a
/// [`PathInstance`](crate::robot::PathInstance) and its [`Constraints`] as a
/// pair of references, or the [`Constraints`] alone. The path instance of a pair
/// must cover the stations of the problem, with equal station ids at equal path
/// parameters. The built problem keeps only a reference to the constraint rows,
/// together with data it computes itself.
///
/// | Input | Path regularity check | Torque coefficients |
/// |---|---|---|
/// | `(&PathInstance, &Constraints)` | yes | from the robot dynamics |
/// | `&Constraints` | no | from `with_torque_coefficients` |
///
/// The [`Constraints`] alone serve rows written by hand, and problems whose
/// stations come from several path instances. In the second case:
///
/// - check each instance with
///   [`PathInstance::check_path_regularity`](crate::robot::PathInstance::check_path_regularity).
///   It does not look across two instances, so make sure yourself that the path
///   goes on smoothly from one to the next;
/// - for torque objectives, join the matrices of
///   [`PathInstance::torque_coefficients`](crate::robot::PathInstance::torque_coefficients)
///   of the instances in one [`TorqueCoefficients`].
#[derive(Clone, Copy)]
pub struct ProblemInput<'a> {
    pub(crate) constraints: &'a Constraints,
    pub(crate) path: Option<&'a dyn PathModel>,
}

impl<'a> ProblemInput<'a> {
    // Rows together with the path and robot behind them.
    pub(crate) fn with_path(constraints: &'a Constraints, path: &'a dyn PathModel) -> Self {
        Self {
            constraints,
            path: Some(path),
        }
    }

    /// The constraint rows.
    #[inline]
    pub fn constraints(&self) -> &'a Constraints {
        self.constraints
    }
}

// Bare constraint rows: no path to check and no dynamics.
impl<'a> From<&'a Constraints> for ProblemInput<'a> {
    #[inline]
    fn from(constraints: &'a Constraints) -> Self {
        Self {
            constraints,
            path: None,
        }
    }
}

impl<'a> From<&'a mut Constraints> for ProblemInput<'a> {
    #[inline]
    fn from(constraints: &'a mut Constraints) -> Self {
        Self::from(&*constraints)
    }
}

// Error for a torque objective on constraints alone: without a path instance
// there is no robot whose dynamics give the joint torques. `built` names what
// the caller builds, such as "problem" or "solver".
pub(crate) fn missing_torque_coefficients(caller: &str, built: &str) -> CoppError {
    CoppError::InvalidInput(
        caller.into(),
        format!(
            "a torque objective needs the joint torques of a robot, and constraints alone \
             carry no robot: build the {built} on a path instance"
        ),
    )
}

// Error for joint torques of a robot without dynamics. `what` names what reads
// the torques, such as "a torque limit" or "a torque objective".
pub(crate) fn robot_without_dynamics(caller: &str, what: &str) -> CoppError {
    CoppError::InvalidInput(
        caller.into(),
        format!(
            "the joint torques for {what} need dynamics, and the robot has none: attach \
             dynamics to the robot, a point mass for tau = ddq"
        ),
    )
}

// Error for a torque objective on a problem that was built without torque
// coefficients.
pub(crate) fn problem_without_torque(caller: &str) -> CoppError {
    CoppError::InvalidInput(
        caller.into(),
        "this problem was built without torque coefficients: build it with the torque \
         objective, or give the coefficients when building it"
            .into(),
    )
}
