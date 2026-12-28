//! Incremental linear-programming kernels in 1D/2D.
//!
//! # Method identity
//! The functions in this module are low-level numeric engines used by TOPP/COPP
//! planners. They operate on half-space form constraints and provide:
//! - direct 1D/2D incremental LP solves,
//! - warm-start interfaces,
//! - helper normalization and shared LP tolerances.
//!
//! COPP's physical LP feasible sets are theoretically compact. Generic
//! incremental prefixes can still be unbounded, and compactness alone does
//! not bound coordinate magnitudes or numerical conditioning.

mod lp1d;
mod lp2d;

pub(crate) use lp1d::{lp_1d, lp_1d_with_index_raw};
pub(crate) use lp2d::{Lp2dNoWarmStart, Lp2dWarmStart, lp_2d_incre_max_y, normalize_lp2d};
pub(super) use lp2d::prefix_product_difference;

/// Safety multiplier used when propagating tolerance across dimension reductions.
const EPS_SCALE: f64 = 10.0;
/// Near-zero threshold for feasibility/normalization branch decisions.
pub(crate) const EPS_ZERO: f64 = 1e-9;
/// Initial half-width used by the fast incremental initializer and its default
/// warm point. Saturated or failed initializers restart from the real rows in
/// the cold unbounded-prefix solver, so this is not a coordinate limit.
pub(crate) const LP_BOUND: f64 = 1e6;
/// Relative floating-point tolerance (about 450 ulps) for cancellation-sensitive
/// comparisons: a quantity computed as a difference of terms is treated as zero
/// when it is below `EPS_ROUNDING` times the magnitude of those terms.
///
/// This is deliberately not the feasibility tolerance. A violation at the
/// rounding level of `a*x + b*y - c` carries no information about the row, and
/// pivoting onto it breaks the incremental invariant when the row is nearly
/// parallel to the active one; a violation above it is real and must pivot,
/// however small it is in absolute terms.
pub(crate) const EPS_ROUNDING: f64 = 1e-13;

/// Scale factor for enlarging the initial box to fit a 2D warm start.
/// Generic incremental LP recovery uses real rows without an expanding box.
pub(crate) const LP_BOX_GROWTH: f64 = 1e3;
/// Fraction of the initializer half-width that sends a generic incremental
/// solve to box-free recovery.
pub(crate) const LP_BOX_SATURATION: f64 = 0.5;

/// Error bound for the sign of a 2x2 determinant, as a multiple of the sum of
/// the magnitudes of the two products that cancel into it.
///
/// This is Shewchuk's `ccwerrboundA = (3 + 16*eps)*eps` with `eps = 2^-53`, the
/// bound under which the floating-point sign of `orient2d` is proven reliable
/// (Shewchuk, *Adaptive Precision Floating-Point Arithmetic and Fast Robust
/// Geometric Predicates*, DCG 18(3), 1997). Comparing the determinant against a
/// fixed epsilon instead would make the test depend on how the rows happen to
/// be scaled: a determinant of `1e-12` is decisive for rows of magnitude
/// `1e-8` and pure noise for rows of magnitude `1e3`.
pub(super) const CCW_ERRBOUND_A: f64 = 3.330_669_073_875_47e-16;

/// LP tolerance bundle for numerical-robustness controls.
///
/// This mirrors the options naming style used in `src/copp` modules
/// (`*Options` + `*OptionsBuilder`) so tolerance policies are explicit and
/// configurable.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LpToleranceOptions {
    /// Base feasibility tolerance used by LP inequality checks.
    pub(crate) feas_tol: f64,
    /// Scale factor applied to the feasibility tolerance at each dimension reduction.
    pub(crate) reduce_dim_scale: f64,
}

/// Builder for [`LpToleranceOptions`].
pub(crate) struct LpToleranceOptionsBuilder {
    pub feas_tol: f64,
    pub reduce_dim_scale: f64,
}

impl Default for LpToleranceOptionsBuilder {
    fn default() -> Self {
        Self {
            feas_tol: EPS_ZERO,
            reduce_dim_scale: EPS_SCALE,
        }
    }
}

impl LpToleranceOptionsBuilder {
    #[inline(always)]
    pub(crate) fn builder() -> Self {
        Self::default()
    }

    #[inline(always)]
    pub(crate) fn feas_tol(mut self, feas_tol: f64) -> Self {
        self.feas_tol = feas_tol;
        self
    }

    #[inline(always)]
    pub(crate) fn reduce_dim_scale(mut self, reduce_dim_scale: f64) -> Self {
        self.reduce_dim_scale = reduce_dim_scale;
        self
    }

    #[inline(always)]
    pub(crate) fn build(self) -> LpToleranceOptions {
        LpToleranceOptions {
            feas_tol: self.feas_tol,
            reduce_dim_scale: self.reduce_dim_scale,
        }
    }
}

impl LpToleranceOptions {
    #[inline(always)]
    pub(crate) fn with_feas_tol(feas_tol: f64) -> Self {
        LpToleranceOptionsBuilder::builder()
            .feas_tol(feas_tol)
            .reduce_dim_scale(EPS_SCALE)
            .build()
    }
}

/// Lightweight key adapter for LP collector implementations.
pub(crate) trait Lp1dKey: Copy {
    fn get_key(&self) -> usize;
}
impl Lp1dKey for usize {
    #[inline(always)]
    fn get_key(&self) -> usize {
        *self
    }
}
impl Lp1dKey for () {
    #[inline(always)]
    fn get_key(&self) -> usize {
        0
    }
}
/// Collector interface for 1D incremental LP diagnostics (active indices).
pub(crate) trait Lp1dIncCollector {
    type Key: Lp1dKey;
    fn collect_1d_id_max(&mut self, index: usize);
    fn collect_1d_id_min(&mut self, index: usize);
    fn clear(&mut self);
    fn enumerate<D, I>(a_b: I) -> impl Iterator<Item = (Self::Key, D)>
    where
        I: Iterator<Item = D>;
}
impl<T: Lp1dIncCollector> Lp1dIncCollector for &mut T {
    type Key = T::Key;
    #[inline(always)]
    fn collect_1d_id_max(&mut self, k: usize) {
        (**self).collect_1d_id_max(k);
    }
    #[inline(always)]
    fn collect_1d_id_min(&mut self, k: usize) {
        (**self).collect_1d_id_min(k);
    }
    #[inline(always)]
    fn clear(&mut self) {
        (**self).clear();
    }
    #[inline(always)]
    fn enumerate<D, I>(a_b: I) -> impl Iterator<Item = (Self::Key, D)>
    where
        I: Iterator<Item = D>,
    {
        T::enumerate(a_b)
    }
}
/// Collector interface extending 1D collector with 2D active-set events.
pub(crate) trait Lp2dIncCollector: Lp1dIncCollector {
    fn collect_2d_id1(&mut self, index: usize);
    fn collect_2d_id0(&mut self, index: usize);
}
impl<T: Lp2dIncCollector> Lp2dIncCollector for &mut T {
    #[inline(always)]
    fn collect_2d_id1(&mut self, index: usize) {
        (**self).collect_2d_id1(index);
    }
    #[inline(always)]
    fn collect_2d_id0(&mut self, index: usize) {
        (**self).collect_2d_id0(index);
    }
}
/// Silent collector that does nothing.
pub(super) struct SilentLpIncCollector;
impl Lp1dIncCollector for SilentLpIncCollector {
    type Key = ();
    #[inline(always)]
    fn collect_1d_id_max(&mut self, _: usize) {}
    #[inline(always)]
    fn collect_1d_id_min(&mut self, _: usize) {}
    #[inline(always)]
    fn clear(&mut self) {}
    #[inline(always)]
    fn enumerate<D, I>(a_b: I) -> impl Iterator<Item = (Self::Key, D)>
    where
        I: Iterator<Item = D>,
    {
        a_b.map(|d| ((), d))
    }
}
impl Lp2dIncCollector for SilentLpIncCollector {
    #[inline(always)]
    fn collect_2d_id1(&mut self, _: usize) {}
    #[inline(always)]
    fn collect_2d_id0(&mut self, _: usize) {}
}

pub(super) struct IndexLpIncCollector {
    // for 1d: (max_index, min_index, unused)
    // for 2d: (index1, index2, unused)
    pub id: (usize, usize, usize),
}
impl IndexLpIncCollector {
    /// Construct collector with sentinel indices.
    pub fn new() -> Self {
        Self {
            id: (usize::MAX - 1, usize::MAX - 1, usize::MAX - 1),
        }
    }
}
impl Lp1dIncCollector for IndexLpIncCollector {
    type Key = usize;
    #[inline(always)]
    fn collect_1d_id_max(&mut self, index: usize) {
        self.id.0 = index;
    }
    #[inline(always)]
    fn collect_1d_id_min(&mut self, index: usize) {
        self.id.1 = index;
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.id = (usize::MAX - 1, usize::MAX - 1, usize::MAX - 1);
    }
    #[inline(always)]
    fn enumerate<D, I>(a_b: I) -> impl Iterator<Item = (Self::Key, D)>
    where
        I: Iterator<Item = D>,
    {
        a_b.enumerate()
    }
}
impl Lp2dIncCollector for IndexLpIncCollector {
    #[inline(always)]
    fn collect_2d_id0(&mut self, index: usize) {
        self.id.0 = index;
    }
    #[inline(always)]
    fn collect_2d_id1(&mut self, index: usize) {
        self.id.1 = index;
    }
}
