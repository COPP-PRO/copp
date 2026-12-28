//! Private Rust/C++ bridge backing the hand-written C++ facade.
//!
//! # Layering
//! Public C++ users should never include or call generated `cxx` artifacts
//! directly. The intended call path is:
//!
//! ```text
//! user C++ code
//!   -> bindings/cpp/include/copp/*.hpp      (stable hand-written facade)
//!   -> bindings/cpp/src/*.cpp              (argument checks and copying)
//!   -> this cxx bridge module              (opaque Rust handles)
//!   -> Rust Path/Robot/Solver implementations
//! ```
//!
//! Keeping this layer private lets the C++ API stay idiomatic (`copp::Path`,
//! `copp::Robot`, namespaces, RAII, overloads) while still using Rust as the
//! source of truth for algorithms and validation.
//!
//! # Data ownership and layout
//! The bridge uses borrowed slices for inputs and boxed opaque Rust result
//! objects for outputs. The C++ facade copies output slices immediately into
//! `std::vector<double>`/`copp::Matrix`, so no Rust-owned slice escapes past the
//! call that produced it. Matrix payloads are column-major unless a
//! [`MatrixDescriptor`] explicitly says otherwise; result matrices follow
//! nalgebra storage and are copied into C++ `Matrix` with the same layout.
//!
//! # Error propagation
//! Rust functions return `Result<T, String>` where the public C++ API should
//! throw `copp::Error`. C++ callbacks may throw `copp::Error` or
//! `std::exception`; `cxx` transports those exceptions as bridge errors, and
//! this module converts them into Rust `PathError` / `RobotDynamicsError` where
//! appropriate.
//!
//! # Thread-safety contract
//! C++ callbacks are stored behind bridge objects that serialize calls with a
//! mutex on the C++ side. Rust traits require `Send + Sync`, so this module
//! marks the bridge wrappers as `Send`/`Sync` with that serialization contract.

// The bridge and facade signatures mirror the flat C++ API argument lists.
#![allow(clippy::too_many_arguments)]

mod scp;

#[cxx::bridge(namespace = "copp::bridge")]
pub mod ffi {
    /// Internal matrix-view descriptor passed by the C++ facade.
    ///
    /// `layout` uses the private bridge convention:
    /// - `0`: column-major, element `(r, c)` at `r + c * leading_dim`
    /// - `1`: row-major, element `(r, c)` at `c + r * leading_dim`
    struct MatrixDescriptor {
        rows: usize,
        cols: usize,
        leading_dim: usize,
        layout: u8,
    }

    /// Internal flattened COPP objective descriptor.
    ///
    /// `kind` mirrors Rust/C objective ids:
    /// - `0`: time
    /// - `1`: linear
    /// - `2`: thermal energy
    /// - `3`: total-variation torque
    ///
    /// Vector payloads live in one flat `objective_data` slice. Linear uses
    /// `first = alpha` and `second = beta`; torque objectives use
    /// `first = normalize`.
    struct ObjectiveDescriptor {
        kind: u8,
        weight: f64,
        first_offset: usize,
        first_len: usize,
        second_offset: usize,
        second_len: usize,
    }

    /// Internal direct-solver metadata copied from Clarabel settings/results.
    ///
    /// `method` uses the private bridge convention:
    /// - `0`: auto
    /// - `1`: qdldl
    /// - `2`: faer
    /// - `3`: mkl
    /// - `4`: panua
    struct LinearSolverInfoBridge {
        method: u8,
        threads: usize,
        direct: bool,
        nnz_a: usize,
        nnz_l: usize,
    }

    /// Internal raw Clarabel settings.
    ///
    /// This mirrors `clarabel::solver::DefaultSettings<f64>` and the public
    /// C++ `copp::clarabel::Settings` type.
    struct ClarabelSettingsBridge {
        max_iter: u32,
        time_limit: f64,
        verbose: bool,
        max_step_fraction: f64,
        tol_gap_abs: f64,
        tol_gap_rel: f64,
        tol_feas: f64,
        tol_infeas_abs: f64,
        tol_infeas_rel: f64,
        tol_ktratio: f64,
        reduced_tol_gap_abs: f64,
        reduced_tol_gap_rel: f64,
        reduced_tol_feas: f64,
        reduced_tol_infeas_abs: f64,
        reduced_tol_infeas_rel: f64,
        reduced_tol_ktratio: f64,
        equilibrate_enable: bool,
        equilibrate_max_iter: u32,
        equilibrate_min_scaling: f64,
        equilibrate_max_scaling: f64,
        linesearch_backtrack_step: f64,
        min_switch_step_length: f64,
        min_terminate_step_length: f64,
        max_threads: u32,
        direct_kkt_solver: bool,
        direct_solve_method: u8,
        static_regularization_enable: bool,
        static_regularization_constant: f64,
        static_regularization_proportional: f64,
        dynamic_regularization_enable: bool,
        dynamic_regularization_eps: f64,
        dynamic_regularization_delta: f64,
        iterative_refinement_enable: bool,
        iterative_refinement_reltol: f64,
        iterative_refinement_abstol: f64,
        iterative_refinement_max_iter: u32,
        iterative_refinement_stop_ratio: f64,
        presolve_enable: bool,
        input_sparse_dropzeros: bool,
    }

    /// Internal Clarabel option bundle.
    struct ClarabelOptionsBridge {
        verbosity: u8,
        allow_almost_solved: bool,
        allow_max_iterations: bool,
        allow_max_time: bool,
        allow_callback_terminated: bool,
        allow_insufficient_progress: bool,
        clarabel_settings: ClarabelSettingsBridge,
    }

    /// Internal validated TOPP3/COPP3 problem metadata.
    struct Topp3ProblemInfoBridge {
        s_len: usize,
        idx_s_final: usize,
        num_stationary_start: usize,
        num_stationary_end: usize,
    }

    /// Internal scalar part of a waypoint-fitting configuration.
    ///
    /// Fields mirror Rust `SmoothingConfig` and public C++
    /// `copp::SmoothingConfig`. Vector payloads (`tolerance_per_axis`, `axes`,
    /// `parameters`) travel as separate borrowed slices; `has_axes` and
    /// `has_parameters` distinguish `None` from an explicit empty vector.
    /// `out_of_range_mode` uses `0 = Error`, `1 = Clamp`.
    struct SmoothingConfigBridge {
        tolerance: f64,
        has_axes: bool,
        has_parameters: bool,
        max_refinements: usize,
        max_segments: usize,
        out_of_range_mode: u8,
    }

    /// Internal TOPP2 violation magnitudes returned by `exceed_topp2`.
    struct ExceedTopp2Bridge {
        exceed_1order: f64,
        exceed_2order: f64,
    }

    /// Internal TOPP3 violation magnitudes returned by `exceed_topp3`.
    struct ExceedTopp3Bridge {
        exceed_1order: f64,
        exceed_2order: f64,
        exceed_3order: f64,
    }

    /// Internal scalar settings of a C++ SCP solver.
    ///
    /// The solver covers the stations `idx_s_start` to `idx_s_final`, both
    /// included. `has_path_regularity_tol` distinguishes `None`.
    struct ScpSolverSettingsBridge {
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
    }

    /// Internal SCP option bundle, as public C++
    /// `copp::solver::topp3::ScpOptions` holds it.
    ///
    /// `has_objective_rel_tol` distinguishes `None`.
    struct ScpOptionsBridge {
        max_iterations: usize,
        has_objective_rel_tol: bool,
        objective_rel_tol: f64,
        consecutive_hits: usize,
        amax_substitute: bool,
    }

    /// Internal handle of a space of a robot, as C++ `copp::Space` stores it.
    ///
    /// The fields mirror the Rust handle: the id of the robot, the position
    /// of the space in the list of the robot (`0` is the configuration
    /// space), and the number of components. No robot has the id `0`.
    #[derive(Clone, Copy)]
    struct SpaceBridge {
        robot: u64,
        index: usize,
        components: usize,
    }

    /// One solve of the C++ `copp::solver::scp::Solver`.
    ///
    /// `kind` numbers the algorithm within its bridge function;
    /// `scp_solver_run_clarabel` takes `0` TOPP3-LP, `1` TOPP3-SOCP, and
    /// `2` COPP3-SOCP. `has_objectives` tells whether the solve replaces the
    /// objectives of the solver by its own.
    struct ScpSolverStepBridge {
        kind: u8,
        update_reference: bool,
        has_objectives: bool,
    }

    /// What a solver problem reads, as C++ `copp::ProblemInput` views it.
    ///
    /// `rows` are the constraint rows. `instance` is the path instance behind
    /// them and `torque` holds torque coefficients given by hand. Where the
    /// C++ input has none, the reference names the empty handle of
    /// `instance_none` or `torque_none`.
    struct ProblemInputBridge<'a> {
        rows: &'a RowsHandle,
        instance: &'a InstanceHandle,
        torque: &'a TorqueHandle,
    }

    // C++ callback objects owned by Rust-side path/robot wrappers.
    //
    // These are declared as opaque generated bridge types. Their concrete
    // definitions live in `bindings/cpp/include/copp/detail/*_bridge.hpp` and
    // `bindings/cpp/src/*.cpp`. Every callback uses batch-style buffers: Rust
    // passes all samples in one call, and C++ fills column-major output slices.
    unsafe extern "C++" {
        include!("copp/detail/path_bridge.hpp");
        include!("copp/detail/robot_bridge.hpp");

        // Batch path evaluator with derivatives up to second order.
        type CppPathEvaluator2nd;
        // Batch path evaluator with derivatives up to third order.
        type CppPathEvaluator3rd;
        // Robot inverse-dynamics callback supplied by C++.
        type CppInverseDynamics;
        // Function bound supplied by C++: one value per joint at a path parameter.
        type CppBoundFunction;

        // Return the evaluator dimension. Used once during path construction.
        fn dim(self: &CppPathEvaluator2nd) -> usize;
        // Fill `q`, `dq`, and `ddq` for all samples in `s`.
        //
        // Buffers are flat column-major matrices of shape `(dim, s.len())`.
        // Any C++ exception is converted by `cxx` into an error result.
        fn evaluate_up_to_2nd(
            self: &CppPathEvaluator2nd,
            s: &[f64],
            q: &mut [f64],
            dq: &mut [f64],
            ddq: &mut [f64],
        ) -> Result<()>;

        // Return the evaluator dimension. Used once during path construction.
        fn dim(self: &CppPathEvaluator3rd) -> usize;
        // Fill second-order outputs from a third-order evaluator.
        //
        // The C++ facade computes and discards `dddq` internally so a
        // third-order path can still satisfy second-order solver requests.
        fn evaluate_up_to_2nd(
            self: &CppPathEvaluator3rd,
            s: &[f64],
            q: &mut [f64],
            dq: &mut [f64],
            ddq: &mut [f64],
        ) -> Result<()>;
        // Fill `q`, `dq`, `ddq`, and `dddq` for all samples in `s`.
        fn evaluate_up_to_3rd(
            self: &CppPathEvaluator3rd,
            s: &[f64],
            q: &mut [f64],
            dq: &mut [f64],
            ddq: &mut [f64],
            dddq: &mut [f64],
        ) -> Result<()>;

        // Return robot dimension / DoF.
        fn dim(self: &CppInverseDynamics) -> usize;
        // Evaluate one inverse-dynamics state.
        //
        // Inputs and output have length `dim`. A robot created without a C++
        // callback never calls this: it has no dynamics or point masses.
        fn inverse_dynamics(
            self: &CppInverseDynamics,
            q: &[f64],
            dq: &[f64],
            ddq: &[f64],
            tau: &mut [f64],
        ) -> Result<()>;

        // Fill `out` with the bound at the path parameter `s`, one value per
        // joint. Any C++ exception is converted by `cxx` into an error result.
        fn evaluate(self: &CppBoundFunction, s: f64, out: &mut [f64]) -> Result<()>;
    }

    // Rust functions exported to the private C++ facade implementation.
    //
    // The declarations below intentionally mirror the public C++ feature
    // groups: version/options, interpolation, path construction/evaluation,
    // robot/constraint operations, and solver entry points. Public C++ headers
    // wrap these raw bridge functions with stronger types and C++ overloads.
    extern "Rust" {
        type PathEval2Result;
        type PathEval3Result;
        type PathEvalQResult;
        type PathHandle;
        type Profile3rdResult;
        type ScpRunResult;
        type ReachSet2Result;
        type ScpSolverRun;
        type RobotHandle;
        type InstanceHandle;
        type LimitSetHandle;
        type RowsHandle;
        type TorqueHandle;
        type LimitsBridge;
        type DerivativesResult;
        type SmoothingReportResult;
        type Copp2SocpResult;
        type Topp3SolverResult;
        type TimeProfile2Result;
        type VecF64Result;

        // Return the Rust crate version string used by `copp::version()`.
        fn version() -> &'static str;

        // Copy Rust-side Clarabel defaults into the C++ settings struct.
        fn clarabel_default_settings() -> ClarabelSettingsBridge;
        // Copy Rust-side Clarabel option defaults into the C++ options struct.
        fn clarabel_default_options() -> ClarabelOptionsBridge;

        // -----------------------------------------------------------------
        // Interpolation helpers.
        //
        // Inputs are borrowed C++ spans. Outputs are boxed Rust vectors or
        // `TimeProfile2Result`, then copied by `bindings/cpp/src/interpolation.cpp`.
        // TOPP2 uses node profile `a[k] = (ds/dt)^2`. TOPP3 uses node profiles
        // `a[k] = (ds/dt)^2` and `b[k] = d^2s/dt^2`; stationary counts describe
        // how many boundary intervals are exactly stationary.
        // -----------------------------------------------------------------
        fn a_to_b_topp2(s: &[f64], a: &[f64]) -> Result<Box<VecF64Result>>;
        fn s_to_t_topp2(s: &[f64], a: &[f64], t0: f64) -> Box<TimeProfile2Result>;
        fn t_to_s_topp2_uniform(
            s: &[f64],
            a: &[f64],
            t_s: &[f64],
            t0: f64,
            dt: f64,
            include_final: bool,
        ) -> Result<Box<VecF64Result>>;
        fn t_to_s_topp2_samples(
            s: &[f64],
            a: &[f64],
            t_s: &[f64],
            t_sample: &[f64],
        ) -> Result<Box<VecF64Result>>;
        fn s_to_t_topp3(
            s: &[f64],
            a: &[f64],
            b: &[f64],
            num_stationary_start: usize,
            num_stationary_end: usize,
            t0: f64,
        ) -> Box<TimeProfile2Result>;
        // Attempt local repairs of interpolated `a(s)` in place. Returns
        // `false` if any attempted repair reported a failure.
        fn force_positive_a_3rd(
            s: &[f64],
            a: &mut [f64],
            b: &mut [f64],
            num_stationary_start: usize,
            num_stationary_end: usize,
            a_min: f64,
        ) -> Result<bool>;
        fn t_to_s_topp3_uniform(
            s: &[f64],
            a: &[f64],
            b: &[f64],
            num_stationary_start: usize,
            num_stationary_end: usize,
            t_s: &[f64],
            t0: f64,
            dt: f64,
            include_final: bool,
        ) -> Result<Box<VecF64Result>>;
        fn t_to_s_topp3_samples(
            s: &[f64],
            a: &[f64],
            b: &[f64],
            num_stationary_start: usize,
            num_stationary_end: usize,
            t_s: &[f64],
            t_sample: &[f64],
        ) -> Result<Box<VecF64Result>>;
        fn ok(self: &TimeProfile2Result) -> bool;
        fn message(self: &TimeProfile2Result) -> String;
        fn t_final(self: &TimeProfile2Result) -> f64;
        fn t_s(self: &TimeProfile2Result) -> &[f64];
        fn a(self: &Profile3rdResult) -> &[f64];
        fn b(self: &Profile3rdResult) -> &[f64];
        fn num_stationary_start(self: &Profile3rdResult) -> usize;
        fn num_stationary_end(self: &Profile3rdResult) -> usize;
        fn profile(self: &ScpRunResult) -> &Profile3rdResult;
        fn iterations(self: &ScpRunResult) -> usize;
        // `0` iteration limit, `1` objective tolerance.
        fn stop_reason(self: &ScpRunResult) -> u8;

        // -----------------------------------------------------------------
        // Path construction and evaluation.
        //
        // `path_from_waypoints` accepts a column-major view described by
        // `(rows, cols, leading_dim)`. The public C++ layer converts row-major
        // inputs before crossing the bridge. Evaluator paths take ownership of
        // opaque C++ callback objects and invoke them through Rust Path traits.
        // -----------------------------------------------------------------
        fn path_from_waypoints(
            data: &[f64],
            rows: usize,
            cols: usize,
            leading_dim: usize,
            order: usize,
            s_min: f64,
            s_max: f64,
            out_of_range_mode: u8,
            parametrization: u8,
            start_state_data: &[f64],
            start_state_rows: usize,
            start_state_cols: usize,
            start_state_leading_dim: usize,
            end_state_data: &[f64],
            end_state_rows: usize,
            end_state_cols: usize,
            end_state_leading_dim: usize,
        ) -> Result<Box<PathHandle>>;
        fn path_from_waypoints_fitting(
            data: &[f64],
            desc: MatrixDescriptor,
            config: SmoothingConfigBridge,
            tolerance_per_axis: &[f64],
            axes: &[usize],
            parameters: &[f64],
        ) -> Result<Box<PathHandle>>;
        fn path_from_evaluator_2nd(
            evaluator: UniquePtr<CppPathEvaluator2nd>,
            s_min: f64,
            s_max: f64,
        ) -> Result<Box<PathHandle>>;
        fn path_from_evaluator_3rd(
            evaluator: UniquePtr<CppPathEvaluator3rd>,
            s_min: f64,
            s_max: f64,
        ) -> Result<Box<PathHandle>>;

        // Exact straight legs. `path_from_line_segment` goes from `start` to
        // `end` on `[s_min, s_max]`, with `out_of_range_mode` as for
        // `path_from_waypoints`; `path_from_polyline_legs` makes one path per
        // pair of consecutive waypoints (columns), on arc-length intervals.
        fn path_from_line_segment(
            start: &[f64],
            end: &[f64],
            s_min: f64,
            s_max: f64,
            out_of_range_mode: u8,
        ) -> Result<Box<PathHandle>>;
        fn path_from_polyline_legs(data: &[f64], desc: MatrixDescriptor) -> Result<Box<PathList>>;

        // Paths in order, shared with the `copp::Path` objects they come from.
        type PathList;
        fn len(self: &PathList) -> usize;
        fn get(self: &PathList, index: usize) -> Result<Box<PathHandle>>;

        fn dim(self: &PathHandle) -> usize;
        fn s_min(self: &PathHandle) -> f64;
        fn s_max(self: &PathHandle) -> f64;
        fn evaluate_q(self: &PathHandle, s: &[f64]) -> Result<Box<PathEvalQResult>>;
        fn evaluate_up_to_2nd(self: &PathHandle, s: &[f64]) -> Result<Box<PathEval2Result>>;
        fn evaluate_up_to_3rd(self: &PathHandle, s: &[f64]) -> Result<Box<PathEval3Result>>;
        // Copy fitting diagnostics; `has_report()` is false for non-fitted paths.
        fn smoothing_report(self: &PathHandle) -> Box<SmoothingReportResult>;

        // Borrow waypoint-fitting diagnostics for immediate C++ copying.
        fn has_report(self: &SmoothingReportResult) -> bool;
        fn axes(self: &SmoothingReportResult) -> &[usize];
        fn segments(self: &SmoothingReportResult) -> usize;
        fn interpolated_segments(self: &SmoothingReportResult) -> usize;
        fn refinements(self: &SmoothingReportResult) -> usize;
        fn fitting_rows(self: &SmoothingReportResult) -> usize;
        fn checked_intervals(self: &SmoothingReportResult) -> usize;
        fn max_errors(self: &SmoothingReportResult) -> &[f64];

        // Borrow position-only evaluation output as a flat column-major slice.
        fn q(self: &PathEvalQResult) -> &[f64];

        // Borrow second-order evaluation outputs as flat column-major slices.
        fn q(self: &PathEval2Result) -> &[f64];
        fn dq(self: &PathEval2Result) -> &[f64];
        fn ddq(self: &PathEval2Result) -> &[f64];

        // Borrow third-order evaluation outputs as flat column-major slices.
        fn q(self: &PathEval3Result) -> &[f64];
        fn dq(self: &PathEval3Result) -> &[f64];
        fn ddq(self: &PathEval3Result) -> &[f64];
        fn dddq(self: &PathEval3Result) -> &[f64];

        // -----------------------------------------------------------------
        // Robot models, path instances, limit sets, and constraint rows.
        //
        // `RobotHandle` backs C++ `Robot` and shares one Rust robot model with
        // every path instance created from it. `InstanceHandle` backs C++
        // `PathInstance`, `LimitSetHandle` backs `LimitSet`, `RowsHandle`
        // backs `Constraints`, and `TorqueHandle` backs `TorqueCoefficients`.
        // Solver problems borrow the rows, with the instance or the
        // coefficients that go with them, through `ProblemInputBridge`.
        // `LimitsBridge` carries one kinematic or torque limit value across
        // the bridge, one bound at a time. Station ids are global, matching
        // Rust. Matrix inputs are accompanied by `MatrixDescriptor` so the
        // bridge accepts row-major and column-major C++ views alike. Spaces
        // cross as `SpaceBridge`; only the configuration space is available.
        // -----------------------------------------------------------------
        fn robot_new(dim: usize) -> Result<Box<RobotHandle>>;
        fn robot_new_with_inverse_dynamics(
            inverse_dynamics: UniquePtr<CppInverseDynamics>,
        ) -> Result<Box<RobotHandle>>;
        // The robot with the given dynamics in place of those it has. The
        // handle moves in and is released when the call fails. A robot takes
        // dynamics only while no path instance shares its model.
        fn robot_with_inverse_dynamics(
            robot: Box<RobotHandle>,
            inverse_dynamics: UniquePtr<CppInverseDynamics>,
        ) -> Result<Box<RobotHandle>>;
        // The robot with point masses of `dim` coordinates, `tau = ddq`, in
        // place of the dynamics it has; as `robot_with_inverse_dynamics`.
        fn robot_with_point_mass(robot: Box<RobotHandle>, dim: usize) -> Result<Box<RobotHandle>>;
        fn dim(self: &RobotHandle) -> usize;
        fn has_inverse_dynamics(self: &RobotHandle) -> bool;
        fn config(self: &RobotHandle) -> SpaceBridge;
        fn track_path(
            self: &RobotHandle,
            space: SpaceBridge,
            path: &PathHandle,
            s: &[f64],
        ) -> Result<Box<InstanceHandle>>;
        fn track_derivatives(
            self: &RobotHandle,
            space: SpaceBridge,
            q_data: &[f64],
            q_desc: MatrixDescriptor,
            dq_data: &[f64],
            dq_desc: MatrixDescriptor,
            ddq_data: &[f64],
            ddq_desc: MatrixDescriptor,
            has_dddq: bool,
            dddq_data: &[f64],
            dddq_desc: MatrixDescriptor,
            s: &[f64],
        ) -> Result<Box<InstanceHandle>>;

        // Limits are assembled one bound at a time. `field`: `0` component
        // velocity, `1` component acceleration, `2` component jerk, `3`
        // torque. `side`: `0` max, `1` min.
        fn limits_new() -> Box<LimitsBridge>;
        fn set_constant(self: &mut LimitsBridge, field: u8, side: u8, value: f64) -> Result<()>;
        fn set_per_component(
            self: &mut LimitsBridge,
            field: u8,
            side: u8,
            values: &[f64],
        ) -> Result<()>;
        fn set_per_station(
            self: &mut LimitsBridge,
            field: u8,
            side: u8,
            values: &[f64],
            desc: MatrixDescriptor,
        ) -> Result<()>;
        fn set_piecewise(
            self: &mut LimitsBridge,
            field: u8,
            side: u8,
            breaks: &[f64],
            values: &[f64],
        ) -> Result<()>;
        fn set_function(
            self: &mut LimitsBridge,
            field: u8,
            side: u8,
            function: UniquePtr<CppBoundFunction>,
        ) -> Result<()>;

        // Path instances. An instance never changes: `instance_with_*` take
        // one and return it with other station ids or another tolerance.
        // `instance_none` is the empty handle that stands for "no path
        // instance" in a `ProblemInputBridge`; every other call fails on it.
        fn instance_none() -> Box<InstanceHandle>;
        fn instance_with_idx_s_start(
            instance: Box<InstanceHandle>,
            idx_s_start: usize,
        ) -> Result<Box<InstanceHandle>>;
        fn instance_with_path_regularity_tol(
            instance: Box<InstanceHandle>,
            tol: f64,
        ) -> Result<Box<InstanceHandle>>;
        fn dim(self: &InstanceHandle) -> Result<usize>;
        fn source(self: &InstanceHandle) -> Result<SpaceBridge>;
        fn s(self: &InstanceHandle) -> Result<&[f64]>;
        fn idx_s_start(self: &InstanceHandle) -> Result<usize>;
        fn path_regularity_tol(self: &InstanceHandle) -> Result<f64>;
        fn torque_coefficients(
            self: &InstanceHandle,
            idx_s_start: usize,
            len: usize,
        ) -> Result<Box<TorqueHandle>>;
        fn eval(
            self: &InstanceHandle,
            space: SpaceBridge,
            s: &[f64],
        ) -> Result<Box<DerivativesResult>>;
        fn check_path_regularity(
            self: &InstanceHandle,
            idx_s_start: usize,
            s_len: usize,
            order: u8,
            tol: f64,
        ) -> Result<()>;
        fn generate_constraints(
            self: &InstanceHandle,
            limits: &LimitSetHandle,
        ) -> Result<Box<RowsHandle>>;

        // Limit sets. A failed `add_*` leaves the set unchanged.
        fn limit_set_new(robot: &RobotHandle) -> Box<LimitSetHandle>;
        fn add_kinematic(
            self: &LimitSetHandle,
            space: SpaceBridge,
            limits: Box<LimitsBridge>,
        ) -> Result<()>;
        fn add_dynamic(self: &LimitSetHandle, limits: Box<LimitsBridge>) -> Result<()>;
        fn is_empty(self: &LimitSetHandle) -> Result<bool>;
        fn duplicate(self: &LimitSetHandle) -> Result<Box<LimitSetHandle>>;

        // Torque coefficients: flat column-major matrices of shape
        // `(dim, len)`, one column per station. `torque_none` is the empty
        // handle that stands for "no coefficients" in a `ProblemInputBridge`.
        fn torque_none() -> Box<TorqueHandle>;
        fn torque_coefficients_new(
            idx_s_start: usize,
            a_data: &[f64],
            a_desc: MatrixDescriptor,
            b_data: &[f64],
            b_desc: MatrixDescriptor,
            g_data: &[f64],
            g_desc: MatrixDescriptor,
        ) -> Result<Box<TorqueHandle>>;
        fn idx_s_start(self: &TorqueHandle) -> usize;
        fn len(self: &TorqueHandle) -> usize;
        fn dim(self: &TorqueHandle) -> usize;
        fn a(self: &TorqueHandle) -> &[f64];
        fn b(self: &TorqueHandle) -> &[f64];
        fn g(self: &TorqueHandle) -> &[f64];
        fn duplicate(self: &TorqueHandle) -> Box<TorqueHandle>;

        // Constraint rows: created empty or by `generate_constraints`, grown by
        // `add_limits`, and written by hand.
        fn constraints_new(capacity: usize) -> Result<Box<RowsHandle>>;
        fn add_limits(
            self: &RowsHandle,
            limits: &LimitSetHandle,
            instance: &InstanceHandle,
        ) -> Result<()>;
        fn append_s(self: &RowsHandle, s: &[f64]) -> Result<()>;
        fn clear_constraints(self: &RowsHandle, keep_idx_s: bool) -> Result<()>;
        fn pop_front_n(self: &RowsHandle, n_cols: usize) -> Result<()>;
        fn pop_back_n(self: &RowsHandle, n_cols: usize) -> Result<()>;
        fn pop_front_until(self: &RowsHandle, idx_s_cut: usize) -> Result<()>;
        fn pop_back_until(self: &RowsHandle, idx_s_cut: usize) -> Result<()>;
        fn add_constraint_1st_vector(
            self: &RowsHandle,
            amax: &[f64],
            idx_s: usize,
        ) -> Result<()>;
        fn add_constraint_1st_matrix(
            self: &RowsHandle,
            amax_data: &[f64],
            amax_desc: MatrixDescriptor,
            idx_s: usize,
        ) -> Result<()>;
        fn add_constraint_2nd(
            self: &RowsHandle,
            acc_a_data: &[f64],
            acc_a_desc: MatrixDescriptor,
            acc_b_data: &[f64],
            acc_b_desc: MatrixDescriptor,
            acc_max_data: &[f64],
            acc_max_desc: MatrixDescriptor,
            idx_s: usize,
            is_negative: bool,
        ) -> Result<()>;
        fn add_constraint_3rd(
            self: &RowsHandle,
            jerk_a_data: &[f64],
            jerk_a_desc: MatrixDescriptor,
            jerk_b_data: &[f64],
            jerk_b_desc: MatrixDescriptor,
            jerk_c_data: &[f64],
            jerk_c_desc: MatrixDescriptor,
            jerk_d_data: &[f64],
            jerk_d_desc: MatrixDescriptor,
            jerk_max_data: &[f64],
            jerk_max_desc: MatrixDescriptor,
            idx_s: usize,
            is_negative: bool,
        ) -> Result<()>;

        // Read-only queries of constraint rows.
        fn len(self: &RowsHandle) -> Result<usize>;
        fn capacity(self: &RowsHandle) -> Result<usize>;
        fn is_empty(self: &RowsHandle) -> Result<bool>;
        fn idx_s_start(self: &RowsHandle) -> Result<usize>;
        fn idx_s_end(self: &RowsHandle) -> Result<usize>;
        fn s_values(
            self: &RowsHandle,
            idx_s_from: usize,
            idx_s_to: usize,
        ) -> Result<Box<VecF64Result>>;
        fn amax_values(
            self: &RowsHandle,
            idx_s_from: usize,
            idx_s_to: usize,
        ) -> Result<Box<VecF64Result>>;
        fn s_value(self: &RowsHandle, idx_s: usize) -> Result<f64>;
        fn amax_value(self: &RowsHandle, idx_s: usize) -> Result<f64>;
        fn topp2_problem_s_len(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
        ) -> Result<usize>;
        fn copp2_problem_s_len(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
        ) -> Result<usize>;
        // Maximum TOPP2/TOPP3 violation magnitudes; NaNs when unavailable.
        fn exceed_topp2(
            self: &RowsHandle,
            idx_s_start: usize,
            a: &[f64],
        ) -> Result<ExceedTopp2Bridge>;
        fn exceed_topp3(
            self: &RowsHandle,
            idx_s_start: usize,
            a: &[f64],
            b: &[f64],
            num_stationary_start: usize,
            num_stationary_end: usize,
        ) -> Result<ExceedTopp3Bridge>;

        // Borrow path-instance evaluation output as flat column-major slices
        // of shape `(rows, cols)`; `dddq` is empty when `has_dddq` is false.
        fn rows(self: &DerivativesResult) -> usize;
        fn cols(self: &DerivativesResult) -> usize;
        fn q(self: &DerivativesResult) -> &[f64];
        fn dq(self: &DerivativesResult) -> &[f64];
        fn ddq(self: &DerivativesResult) -> &[f64];
        fn has_dddq(self: &DerivativesResult) -> bool;
        fn dddq(self: &DerivativesResult) -> &[f64];

        // -----------------------------------------------------------------
        // TOPP2 / COPP2 solver entry points.
        //
        // Public C++ `Problem` constructors validate interval length first via
        // `*_problem_s_len`. Solver functions then borrow the same input and
        // return either an accepted `a` profile or an expert result.
        // -----------------------------------------------------------------
        fn reach_set2_backward(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            lp_feas_tol: f64,
            a_cmp_abs_tol: f64,
            a_cmp_rel_tol: f64,
            verbosity: u8,
        ) -> Result<Box<ReachSet2Result>>;
        fn reach_set2_bidirectional(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            lp_feas_tol: f64,
            a_cmp_abs_tol: f64,
            a_cmp_rel_tol: f64,
            verbosity: u8,
        ) -> Result<Box<ReachSet2Result>>;
        fn topp2_ra_solve(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            lp_feas_tol: f64,
            a_cmp_abs_tol: f64,
            a_cmp_rel_tol: f64,
            verbosity: u8,
        ) -> Result<Box<VecF64Result>>;
        fn copp2_socp_solve(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
            options: ClarabelOptionsBridge,
        ) -> Result<Box<VecF64Result>>;
        fn copp2_socp_solve_expert(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            idx_s_final: usize,
            a_start: f64,
            a_final: f64,
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Copp2SocpResult>>;

        // -----------------------------------------------------------------
        // TOPP3 / COPP3 solver entry points.
        //
        // Preparation linearizes the third-order constraints and returns the
        // stationary interval counts. Each solve linearizes the constraints
        // again using the reference profiles stored in the C++ problem. An
        // empty `amax_substitute` keeps the first-order bounds of the rows.
        // -----------------------------------------------------------------
        fn topp3_problem_prepare(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
        ) -> Result<Topp3ProblemInfoBridge>;
        fn topp3_lp_solve(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Profile3rdResult>>;
        fn topp3_lp_solve_expert(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Topp3SolverResult>>;
        fn topp3_socp_solve(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Profile3rdResult>>;
        fn topp3_socp_solve_expert(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Topp3SolverResult>>;
        fn copp3_problem_prepare(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
        ) -> Result<Topp3ProblemInfoBridge>;
        fn copp3_socp_solve(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Profile3rdResult>>;
        fn copp3_socp_solve_expert(
            self: &ProblemInputBridge,
            idx_s_start: usize,
            a_linearization: &[f64],
            b_linearization: &[f64],
            a_start: f64,
            a_final: f64,
            b_start: f64,
            b_final: f64,
            num_stationary_max_start: usize,
            num_stationary_max_end: usize,
            a_linearization_floor: f64,
            amax_substitute: &[f64],
            has_path_regularity_tol: bool,
            path_regularity_tol: f64,
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
            options: ClarabelOptionsBridge,
        ) -> Result<Box<Topp3SolverResult>>;


        // -----------------------------------------------------------------
        // Whole-path SCP solver. The C++ object keeps its settings, its
        // reference and its last result; each call builds the Rust solver
        // over them again and returns what the C++ object must keep.
        fn scp_solver_check(
            self: &ProblemInputBridge,
            settings: ScpSolverSettingsBridge,
            a_ref: &[f64],
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
        ) -> Result<()>;
        fn scp_solver_run_clarabel(
            self: &ProblemInputBridge,
            settings: ScpSolverSettingsBridge,
            a_ref: &[f64],
            objectives: &[ObjectiveDescriptor],
            objective_data: &[f64],
            step: ScpSolverStepBridge,
            call_objectives: &[ObjectiveDescriptor],
            call_objective_data: &[f64],
            options: ClarabelOptionsBridge,
            options_scp: ScpOptionsBridge,
        ) -> Result<Box<ScpSolverRun>>;
        fn solved(self: &ScpSolverRun) -> bool;
        fn result(self: &ScpSolverRun) -> &ScpRunResult;
        fn has_a_ref(self: &ScpSolverRun) -> bool;
        fn a_ref(self: &ScpSolverRun) -> &[f64];
        fn error(self: &ScpSolverRun) -> &str;

        // Borrow a generic vector result.
        fn values(self: &VecF64Result) -> &[f64];
        // Borrow second-order reachable interval arrays.
        fn a_max(self: &ReachSet2Result) -> &[f64];
        fn a_min(self: &ReachSet2Result) -> &[f64];

        // Borrow COPP2-SOCP expert fields.
        fn has_a(self: &Copp2SocpResult) -> bool;
        fn a(self: &Copp2SocpResult) -> &[f64];
        fn x(self: &Copp2SocpResult) -> &[f64];
        fn z(self: &Copp2SocpResult) -> &[f64];
        fn s(self: &Copp2SocpResult) -> &[f64];
        fn solver_status(self: &Copp2SocpResult) -> u8;
        fn obj_val(self: &Copp2SocpResult) -> f64;
        fn obj_val_dual(self: &Copp2SocpResult) -> f64;
        fn solve_time(self: &Copp2SocpResult) -> f64;
        fn iterations(self: &Copp2SocpResult) -> u32;
        fn r_prim(self: &Copp2SocpResult) -> f64;
        fn r_dual(self: &Copp2SocpResult) -> f64;
        fn linsolver(self: &Copp2SocpResult) -> LinearSolverInfoBridge;
        fn has_objective_value(self: &Copp2SocpResult) -> bool;
        fn objective_value(self: &Copp2SocpResult) -> f64;
        fn objective_terms(self: &Copp2SocpResult) -> &[f64];

        // Borrow shared TOPP3/COPP3 expert result fields.
        fn has_profile(self: &Topp3SolverResult) -> bool;
        fn profile_a(self: &Topp3SolverResult) -> &[f64];
        fn profile_b(self: &Topp3SolverResult) -> &[f64];
        fn profile_num_stationary_start(self: &Topp3SolverResult) -> usize;
        fn profile_num_stationary_end(self: &Topp3SolverResult) -> usize;
        fn x(self: &Topp3SolverResult) -> &[f64];
        fn z(self: &Topp3SolverResult) -> &[f64];
        fn s(self: &Topp3SolverResult) -> &[f64];
        fn solver_status(self: &Topp3SolverResult) -> u8;
        fn obj_val(self: &Topp3SolverResult) -> f64;
        fn obj_val_dual(self: &Topp3SolverResult) -> f64;
        fn solve_time(self: &Topp3SolverResult) -> f64;
        fn iterations(self: &Topp3SolverResult) -> u32;
        fn r_prim(self: &Topp3SolverResult) -> f64;
        fn r_dual(self: &Topp3SolverResult) -> f64;
        fn linsolver(self: &Topp3SolverResult) -> LinearSolverInfoBridge;
        fn has_objective_value(self: &Topp3SolverResult) -> bool;
        fn objective_value(self: &Topp3SolverResult) -> f64;
        fn objective_terms(self: &Topp3SolverResult) -> &[f64];
    }
}

use crate::copp::constraints::{Constraints, ModePopConstraints};
use crate::copp::copp2::opt2::copp2_socp::objective_value_copp2_opt;
use crate::copp::copp3::opt3::copp3_socp::objective_value_copp3_opt;
use crate::copp::{
    ClarabelOptionsBuilder, CoppObjective, InterpolationMode, ProblemInput, TorqueCoefficients,
};
use crate::path::{
    OutOfRangeMode, Parametrization, Path, PathDerivatives, SmoothingConfig, SmoothingReport,
    SmoothingTolerance, SplineConfig,
};
use crate::{
    diag::{PathError, RobotDynamicsError, Verbosity},
    path::{PathEvaluator2nd, PathEvaluator3rd},
    robot::{
        Bound, Dynamics, KinematicLimits, LimitSet, PathInstance, PathSource, PointMass, Robot,
        SignedBound, Space, TorqueLimits,
    },
};
use scp::ScpSolverRun;
use clarabel::solver::{DefaultSettings, DefaultSolution, LinearSolverInfo, SolverStatus};
use cxx::UniquePtr;
use nalgebra::{Const, DMatrix, DMatrixView, Dyn};
use std::cell::{RefCell, UnsafeCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Run the body of one bridge function and turn a panic into an error.
///
/// A panic that reached the C++ side would abort the process; as an error it
/// becomes a C++ exception.
fn catch_bridge_panic<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            if let Some(msg) = payload.downcast_ref::<&'static str>() {
                Err(format!("internal panic in solver bridge: {msg}"))
            } else if let Some(msg) = payload.downcast_ref::<String>() {
                Err(format!("internal panic in solver bridge: {msg}"))
            } else {
                Err("internal panic in solver bridge".to_string())
            }
        }
    }
}

/// Copy a slice received from C++, reporting a failed allocation as an error.
fn try_clone_slice<T: Copy>(slice: &[T], name: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(slice.len())
        .map_err(|_| format!("{name}: allocation failed"))?;
    out.extend_from_slice(slice);
    Ok(out)
}

/// Rust adapter that implements [`PathEvaluator2nd`] by calling a C++ callback.
///
/// The public C++ object owns the user lambda. Rust owns this adapter through
/// `Path::from_evaluator_2nd`, and every evaluation crosses back into C++ once
/// per batch of samples. The `dim` field is cached because Rust path traits need
/// the dimension without making a callback call.
struct CppEvaluator2nd {
    inner: UniquePtr<ffi::CppPathEvaluator2nd>,
    dim: usize,
}

// SAFETY: Calls into the C++ evaluator are serialized by the C++ bridge object.
// The public C++ contract also treats callbacks as owned by `Path` and requires
// user captures to remain valid for the callback lifetime.
unsafe impl Send for CppEvaluator2nd {}
unsafe impl Sync for CppEvaluator2nd {}

impl PathEvaluator2nd for CppEvaluator2nd {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.inner
            .evaluate_up_to_2nd(s, q, dq, ddq)
            .map_err(|error| PathError::EvaluatorError {
                message: error.to_string(),
            })
    }
}

/// Rust adapter that implements both second- and third-order path traits.
///
/// A third-order C++ evaluator can serve second-order consumers as well. The C++
/// side computes all derivatives and discards `dddq` for second-order calls,
/// keeping callback semantics simple and consistent.
struct CppEvaluator3rd {
    inner: UniquePtr<ffi::CppPathEvaluator3rd>,
    dim: usize,
}

// SAFETY: Calls into the C++ evaluator are serialized by the C++ bridge object.
// The public C++ contract also treats callbacks as owned by `Path` and requires
// user captures to remain valid for the callback lifetime.
unsafe impl Send for CppEvaluator3rd {}
unsafe impl Sync for CppEvaluator3rd {}

impl PathEvaluator2nd for CppEvaluator3rd {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.inner
            .evaluate_up_to_2nd(s, q, dq, ddq)
            .map_err(|error| PathError::EvaluatorError {
                message: error.to_string(),
            })
    }
}

impl PathEvaluator3rd for CppEvaluator3rd {
    fn evaluate_up_to_3rd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
        dddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.inner
            .evaluate_up_to_3rd(s, q, dq, ddq, dddq)
            .map_err(|error| PathError::EvaluatorError {
                message: error.to_string(),
            })
    }
}

/// Rust-side path handle owned by `copp::Path`.
///
/// The C++ facade stores this as `rust::Box<bridge::PathHandle>` inside a PIMPL.
/// It is opaque to public C++ headers, so changing the Rust path representation
/// does not change the public C++ ABI surface. The path sits behind an `Arc`
/// so path instances can share it without copying it.
pub struct PathHandle {
    inner: Arc<Path>,
}

const MAX_BRIDGE_MATRIX_ELEMS: usize = 1usize << 29;
const MAX_BRIDGE_ROBOT_DIM: usize = 1usize << 20;

fn optional_column_major_matrix(
    data: &[f64],
    rows: usize,
    cols: usize,
    leading_dim: usize,
    name: &str,
) -> Result<Option<DMatrix<f64>>, String> {
    if rows == 0 && cols == 0 && data.is_empty() {
        return Ok(None);
    }
    if rows == 0 || cols == 0 {
        return Err(format!(
            "path_from_waypoints: `{name}` must either be empty or have positive rows and cols"
        ));
    }
    if leading_dim < rows {
        return Err(format!(
            "path_from_waypoints: `{name}` leading_dim must be at least rows"
        ));
    }
    let total_elems = rows
        .checked_mul(cols)
        .filter(|&count| count <= MAX_BRIDGE_MATRIX_ELEMS)
        .ok_or_else(|| format!("path_from_waypoints: `{name}` matrix dimensions overflow"))?;
    let required_len = leading_dim
        .checked_mul(cols.saturating_sub(1))
        .and_then(|prefix| prefix.checked_add(rows))
        .ok_or_else(|| format!("path_from_waypoints: `{name}` matrix view size overflow"))?;
    if data.len() < required_len {
        return Err(format!(
            "path_from_waypoints: `{name}` data is shorter than shape"
        ));
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(total_elems)
        .map_err(|_| format!("path_from_waypoints: `{name}` matrix allocation failed"))?;
    for col in 0..cols {
        let start = col * leading_dim;
        values.extend_from_slice(&data[start..start + rows]);
    }
    Ok(Some(DMatrix::from_vec(rows, cols, values)))
}

/// Owned position-only path-evaluation result.
///
/// `q` is a flat column-major matrix with shape `(path.dim(), s.len())`.
pub struct PathEvalQResult {
    q: Vec<f64>,
}

/// Owned second-order path-evaluation result.
///
/// All arrays are flat column-major matrices with identical shape
/// `(path.dim(), s.len())`.
pub struct PathEval2Result {
    q: Vec<f64>,
    dq: Vec<f64>,
    ddq: Vec<f64>,
}

/// Owned third-order path-evaluation result.
///
/// All arrays are flat column-major matrices with identical shape
/// `(path.dim(), s.len())`.
pub struct PathEval3Result {
    q: Vec<f64>,
    dq: Vec<f64>,
    ddq: Vec<f64>,
    dddq: Vec<f64>,
}

/// Owned waypoint-fitting diagnostics copied from Rust [`SmoothingReport`].
///
/// `report` is `None` for paths that were not built by waypoint fitting; the
/// C++ facade then returns `std::nullopt` from `Path::smoothing_report()`.
pub struct SmoothingReportResult {
    report: Option<SmoothingReport>,
}

/// Time-interpolation result used by TOPP2 and TOPP3 interpolation.
///
/// This object deliberately carries `ok/message` instead of returning
/// `Result<Box<_>, String>` for `s_to_t_*`: the Rust interpolation functions
/// can report a meaningful failed profile while still letting C++ inspect a
/// uniform result shape and convert the message to `copp::Error`.
pub struct TimeProfile2Result {
    ok: bool,
    message: String,
    t_final: f64,
    t_s: Vec<f64>,
}

/// Owned third-order profile copied from Rust solver output.
///
/// `a` and `b` are node-based arrays of equal length. `num_stationary` stores
/// `(start, end)` interval counts so C++ interpolation can reconstruct the same
/// stationary-boundary semantics as Rust/Python.
pub struct Profile3rdResult {
    a: Vec<f64>,
    b: Vec<f64>,
    num_stationary: (usize, usize),
}

/// Shared expert result for TOPP3-LP, TOPP3-SOCP, and COPP3-SOCP.
///
/// `profile` is optional because Clarabel can return diagnostics for statuses
/// that are not accepted by the provided C++ options. Objective diagnostics are
/// present for COPP3 and absent for plain TOPP3.
pub struct Topp3SolverResult {
    profile: Option<Profile3rdResult>,
    x: Vec<f64>,
    z: Vec<f64>,
    s: Vec<f64>,
    solver_status: u8,
    obj_val: f64,
    obj_val_dual: f64,
    solve_time: f64,
    iterations: u32,
    r_prim: f64,
    r_dual: f64,
    linsolver: ffi::LinearSolverInfoBridge,
    objective_value: Option<f64>,
    objective_terms: Vec<f64>,
}

/// Rust adapter that implements [`Dynamics`] by calling a C++ callback.
///
/// The C++ facade owns the user callback inside the bridge object, and the
/// robot model owns this adapter for its whole life: the dynamics of a robot
/// are fixed at construction. The dimension is cached so the model can read it
/// without crossing the bridge.
struct CppDynamics {
    inner: UniquePtr<ffi::CppInverseDynamics>,
    dim: usize,
}

// SAFETY: The C++ bridge object serializes calls into the user callback with a
// mutex, and the public C++ contract requires captured state to stay valid for
// the life of the robot and of every path instance of it.
unsafe impl Send for CppDynamics {}
// SAFETY: Same reasoning as `Send`.
unsafe impl Sync for CppDynamics {}

impl Dynamics for CppDynamics {
    fn dim(&self) -> usize {
        self.dim
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        if [q.len(), dq.len(), ddq.len(), tau.len()]
            .iter()
            .any(|&len| len != self.dim)
        {
            return Err(RobotDynamicsError::new(format!(
                "inverse_dynamics received inconsistent dimensions: expected {}, got q={}, dq={}, ddq={}, tau={}",
                self.dim,
                q.len(),
                dq.len(),
                ddq.len(),
                tau.len()
            )));
        }
        self.inner
            .inverse_dynamics(q, dq, ddq, tau)
            .map_err(|error| RobotDynamicsError::new(error.to_string()))
    }
}

thread_local! {
    // Message of the C++ bound function that failed during the current bridge
    // call; see `with_callback_scope`.
    static CALLBACK_FAILURE: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn record_callback_failure(message: String) {
    let _ = CALLBACK_FAILURE.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = Some(message);
        }
    });
}

fn take_callback_failure() -> Option<String> {
    CALLBACK_FAILURE
        .try_with(|slot| slot.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
        .ok()
        .flatten()
}

fn restore_callback_failure(previous: Option<String>) {
    let _ = CALLBACK_FAILURE.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = previous;
        }
    });
}

/// Run `run`, which may call C++ bound functions, and convert its error.
///
/// A bound function cannot return an error through the Rust core. A failing
/// C++ function therefore records its message and reports `NaN`, which the
/// core rejects with a generic message; that message is replaced here by the
/// recorded one, so the C++ caller sees the text of the original exception.
fn with_callback_scope<T>(
    run: impl FnOnce() -> Result<T, crate::diag::CoppError>,
) -> Result<T, String> {
    let previous = take_callback_failure();
    let outcome = run();
    let failure = take_callback_failure();
    restore_callback_failure(previous);
    outcome.map_err(|error| failure.unwrap_or_else(|| copp_error_to_bridge_message(error)))
}

/// Rust adapter that evaluates a C++ function bound for [`Bound::from_fn`].
struct CppBound {
    inner: UniquePtr<ffi::CppBoundFunction>,
    name: &'static str,
    side: &'static str,
}

// SAFETY: The C++ bridge object serializes calls into the user function with a
// mutex, and the public C++ contract requires captured state to stay valid
// while a limit set holds the bound.
unsafe impl Send for CppBound {}
// SAFETY: Same reasoning as `Send`.
unsafe impl Sync for CppBound {}

impl CppBound {
    fn call(&self, s: f64, out: &mut [f64]) {
        if let Err(error) = self.inner.evaluate(s, out) {
            record_callback_failure(
                crate::diag::CoppError::InvalidInput(
                    self.name.into(),
                    format!(
                        "the {} bound function failed at s = {s}: {error}",
                        self.side
                    ),
                )
                .to_string(),
            );
            out.fill(f64::NAN);
        }
    }
}

/// Names of the `LimitsBridge` fields, by bridge id.
const LIMIT_FIELDS: &[&str] = &[
    "component_velocity",
    "component_acceleration",
    "component_jerk",
    "torque",
];

/// Names of the sides of a signed bound, by bridge id.
const LIMIT_SIDES: [&str; 2] = ["max", "min"];

/// Kinematic or torque limits sent from C++, one bound at a time.
///
/// `bounds[field][side]` uses the ids of `LIMIT_FIELDS` and `LIMIT_SIDES`. The
/// C++ facade fills the fields of one public `KinematicLimits` value (fields
/// `0..=2`) or one `TorqueLimits` value (field `3`).
pub struct LimitsBridge {
    bounds: [[Option<Bound>; 2]; LIMIT_FIELDS.len()],
}

/// Path derivatives copied from [`PathInstance::eval`].
///
/// Every matrix is flat column-major with shape `(rows, cols)`: one column per
/// value of `s`.
pub struct DerivativesResult {
    rows: usize,
    cols: usize,
    q: Vec<f64>,
    dq: Vec<f64>,
    ddq: Vec<f64>,
    dddq: Option<Vec<f64>>,
}

const BORROW_EXCLUSIVE: usize = usize::MAX;
const BORROW_MAX_SHARED: usize = usize::MAX - 1;

/// Value shared with C++ behind an atomic borrow flag.
///
/// Bridge methods take `&self`, and a C++ callback may re-enter the same
/// handle while a method runs. Every access therefore takes a shared
/// (`1..usize::MAX - 1`) or exclusive (`usize::MAX`) RAII guard first; a
/// conflicting access fails with an error instead of aliasing `&mut`
/// references across the FFI boundary.
struct BorrowCell<T> {
    name: &'static str,
    borrows: AtomicUsize,
    value: UnsafeCell<T>,
}

// SAFETY: Moving the cell moves the `T` inside it.
unsafe impl<T: Send> Send for BorrowCell<T> {}
// SAFETY: A shared guard hands out `&T`, which needs `T: Sync`. The exclusive
// guard hands out `&mut T` only after the `0 -> usize::MAX` transition, so no
// other guard exists; it may run on any thread holding a reference, which
// needs `T: Send`.
unsafe impl<T: Send + Sync> Sync for BorrowCell<T> {}

struct ReadGuard<'a, T> {
    cell: &'a BorrowCell<T>,
}

impl<T> std::ops::Deref for ReadGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: `self` holds a shared borrow (`1..usize::MAX - 1`), so no
        // `WriteGuard` exists concurrently.
        unsafe { &*self.cell.value.get() }
    }
}

impl<T> Drop for ReadGuard<'_, T> {
    fn drop(&mut self) {
        let prev = self.cell.borrows.fetch_sub(1, Ordering::Release);
        debug_assert!((1..BORROW_EXCLUSIVE).contains(&prev));
    }
}

struct WriteGuard<'a, T> {
    cell: &'a BorrowCell<T>,
}

impl<T> std::ops::Deref for WriteGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: `self` holds the exclusive borrow (`usize::MAX`).
        unsafe { &*self.cell.value.get() }
    }
}

impl<T> std::ops::DerefMut for WriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `self` holds the exclusive borrow (`usize::MAX`), so no other
        // `ReadGuard` or `WriteGuard` exists.
        unsafe { &mut *self.cell.value.get() }
    }
}

impl<T> Drop for WriteGuard<'_, T> {
    fn drop(&mut self) {
        let prev = self.cell.borrows.swap(0, Ordering::Release);
        debug_assert_eq!(prev, BORROW_EXCLUSIVE);
    }
}

impl<T> BorrowCell<T> {
    fn new(name: &'static str, value: T) -> Self {
        Self {
            name,
            borrows: AtomicUsize::new(0),
            value: UnsafeCell::new(value),
        }
    }

    fn read(&self) -> Result<ReadGuard<'_, T>, String> {
        let mut cur = self.borrows.load(Ordering::Relaxed);
        loop {
            if cur >= BORROW_MAX_SHARED {
                return Err(format!(
                    "{} is currently mutably borrowed (reentrant or concurrent access is not allowed)",
                    self.name
                ));
            }
            match self.borrows.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(ReadGuard { cell: self }),
                Err(actual) => cur = actual,
            }
        }
    }

    fn write(&self) -> Result<WriteGuard<'_, T>, String> {
        self.borrows
            .compare_exchange(0, BORROW_EXCLUSIVE, Ordering::Acquire, Ordering::Relaxed)
            .map(|_| WriteGuard { cell: self })
            .map_err(|_| {
                format!(
                    "{} is currently borrowed (reentrant or concurrent mutation is not allowed)",
                    self.name
                )
            })
    }
}

/// Rust-side robot handle owned by C++ `copp::Robot`.
///
/// The robot model sits behind an `Arc` shared with every path instance of the
/// robot, so an instance may outlive the C++ `Robot`.
pub struct RobotHandle {
    dim: usize,
    has_dynamics: bool,
    model: Arc<Robot>,
}

/// Rust-side path instance owned by C++ `copp::PathInstance`.
///
/// The instance shares the robot model, so it has no lifetime. `None` is the
/// empty handle of `instance_none`: it stands for "no path instance" where a
/// `ProblemInputBridge` needs a reference.
pub struct InstanceHandle {
    instance: Option<PathInstance<'static>>,
}

/// Rust-side limit set owned by C++ `copp::LimitSet`.
pub struct LimitSetHandle {
    /// The configuration space of the robot of the set.
    config: Space,
    limits: BorrowCell<LimitSet>,
}

/// Rust-side constraint rows owned by C++ `copp::Constraints`.
///
/// Solver problems borrow it through C++ `copp::ProblemInput`.
pub struct RowsHandle {
    rows: BorrowCell<Constraints>,
}

/// Rust-side torque coefficients owned by C++ `copp::TorqueCoefficients`.
///
/// `None` is the empty handle of `torque_none`, like the empty
/// `InstanceHandle`.
pub struct TorqueHandle {
    coefficients: Option<TorqueCoefficients>,
}

// C++ holds the handles by reference and may read one from several threads.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<RobotHandle>();
    shared::<InstanceHandle>();
    shared::<LimitSetHandle>();
    shared::<RowsHandle>();
    shared::<TorqueHandle>();
};

/// Owned vector result returned across the private C++ bridge.
///
/// `cxx` borrows slices from opaque Rust objects safely. The C++ facade copies
/// this slice immediately into `std::vector<double>`, so the Rust box can be
/// dropped right after conversion.
pub struct VecF64Result {
    values: Vec<f64>,
}

/// Owned reachable-set result returned to the C++ solver facade.
///
/// The field order follows the Rust/Python convention: `a_max` first, `a_min`
/// second. C++ copies both slices into `std::vector<double>` immediately.
pub struct ReachSet2Result {
    a_max: Vec<f64>,
    a_min: Vec<f64>,
}

/// Owned COPP2-SOCP expert result returned across the private C++ bridge.
///
/// `a` is populated only when the Clarabel status is accepted by the supplied
/// options. Raw Clarabel vectors and diagnostics are copied regardless of
/// status when the solve itself succeeds.
pub struct Copp2SocpResult {
    a: Option<Vec<f64>>,
    x: Vec<f64>,
    z: Vec<f64>,
    s: Vec<f64>,
    solver_status: u8,
    obj_val: f64,
    obj_val_dual: f64,
    solve_time: f64,
    iterations: u32,
    r_prim: f64,
    r_dual: f64,
    linsolver: ffi::LinearSolverInfoBridge,
    objective_value: Option<f64>,
    objective_terms: Vec<f64>,
}

/// Build a Rust spline path from a C++ waypoint matrix.
///
/// # Inputs
/// - `data`: backing slice for a column-major matrix view.
/// - `rows`: path dimension.
/// - `cols`: number of waypoint columns.
/// - `leading_dim`: physical stride between adjacent columns.
/// - `order`: spline order forwarded to Rust [`SplineConfig`].
/// - `s_min`, `s_max`: path-parameter range.
/// - `out_of_range_mode`: private bridge enum (`0 = Error`, `1 = Clamp`).
/// - `parametrization`: private bridge enum (`0 = Uniform`).
///
/// # Output
/// Returns an opaque [`PathHandle`] that owns the Rust path. The C++ facade
/// wraps it in RAII and exposes `copp::Path`.
fn path_from_waypoints(
    data: &[f64],
    rows: usize,
    cols: usize,
    leading_dim: usize,
    order: usize,
    s_min: f64,
    s_max: f64,
    out_of_range_mode: u8,
    parametrization: u8,
    start_state_data: &[f64],
    start_state_rows: usize,
    start_state_cols: usize,
    start_state_leading_dim: usize,
    end_state_data: &[f64],
    end_state_rows: usize,
    end_state_cols: usize,
    end_state_leading_dim: usize,
) -> Result<Box<PathHandle>, String> {
    catch_bridge_panic(|| {
        if rows == 0 {
            return Err("path_from_waypoints: `rows` must be positive".into());
        }
        if cols < 2 {
            return Err("path_from_waypoints: `cols` must be at least 2".into());
        }
        if leading_dim < rows {
            return Err("path_from_waypoints: `leading_dim` must be at least `rows`".into());
        }
        let required_len = leading_dim
            .checked_mul(cols - 1)
            .and_then(|prefix| prefix.checked_add(rows))
            .ok_or_else(|| "path_from_waypoints: matrix view size overflow".to_string())?;
        if data.len() < required_len {
            return Err("path_from_waypoints: matrix view data is shorter than shape".into());
        }

        let out_of_range_mode = match out_of_range_mode {
            0 => OutOfRangeMode::Error,
            1 => OutOfRangeMode::Clamp,
            other => {
                return Err(format!(
                    "path_from_waypoints: unsupported out_of_range_mode {other}"
                ));
            }
        };
        let parametrization = match parametrization {
            0 => Parametrization::Uniform,
            other => {
                return Err(format!(
                    "path_from_waypoints: unsupported parametrization {other}"
                ));
            }
        };

        let waypoints = DMatrixView::from_slice_with_strides_generic(
            data,
            Dyn(rows),
            Dyn(cols),
            Const::<1>,
            Dyn(leading_dim),
        );
        let start_state = optional_column_major_matrix(
            start_state_data,
            start_state_rows,
            start_state_cols,
            start_state_leading_dim,
            "start_state",
        )?;
        let end_state = optional_column_major_matrix(
            end_state_data,
            end_state_rows,
            end_state_cols,
            end_state_leading_dim,
            "end_state",
        )?;
        let config = SplineConfig {
            order,
            parametrization,
            s_min,
            s_max,
            out_of_range_mode,
            start_state,
            end_state,
        };
        let inner = Path::from_waypoints_interpolating_view(waypoints, config)
            .map_err(|error| error.to_string())?;

        Ok(Box::new(PathHandle {
            inner: Arc::new(inner),
        }))
    })
}

/// Build a tolerance-fitted Rust path from a C++ waypoint matrix.
///
/// # Inputs
/// - `data`, `desc`: waypoint matrix view described by [`MatrixDescriptor`];
///   it is copied into an owned column-major matrix before fitting.
/// - `config`: scalar [`SmoothingConfig`] fields.
/// - `tolerance_per_axis`: empty selects `SmoothingTolerance::Uniform(config.tolerance)`;
///   otherwise `SmoothingTolerance::PerAxis` in selected-axis order.
/// - `axes`, `parameters`: forwarded as `Some(..)` only when
///   `config.has_axes` / `config.has_parameters` is true.
///
/// # Output
/// Returns an opaque [`PathHandle`] whose path keeps its [`SmoothingReport`].
fn path_from_waypoints_fitting(
    data: &[f64],
    desc: ffi::MatrixDescriptor,
    config: ffi::SmoothingConfigBridge,
    tolerance_per_axis: &[f64],
    axes: &[usize],
    parameters: &[f64],
) -> Result<Box<PathHandle>, String> {
    catch_bridge_panic(|| {
        let waypoints = matrix_from_bridge("path_from_waypoints_fitting: waypoints", data, desc)?;
        if waypoints.nrows() == 0 {
            return Err("path_from_waypoints_fitting: `rows` must be positive".into());
        }
        if waypoints.ncols() < 2 {
            return Err("path_from_waypoints_fitting: `cols` must be at least 2".into());
        }

        let out_of_range_mode = match config.out_of_range_mode {
            0 => OutOfRangeMode::Error,
            1 => OutOfRangeMode::Clamp,
            other => {
                return Err(format!(
                    "path_from_waypoints_fitting: unsupported out_of_range_mode {other}"
                ));
            }
        };
        let tolerance = if tolerance_per_axis.is_empty() {
            SmoothingTolerance::Uniform(config.tolerance)
        } else {
            SmoothingTolerance::PerAxis(try_clone_slice(
                tolerance_per_axis,
                "path_from_waypoints_fitting: tolerance_per_axis",
            )?)
        };

        let smoothing = SmoothingConfig {
            tolerance,
            axes: config
                .has_axes
                .then(|| try_clone_slice(axes, "path_from_waypoints_fitting: axes"))
                .transpose()?,
            parameters: config
                .has_parameters
                .then(|| try_clone_slice(parameters, "path_from_waypoints_fitting: parameters"))
                .transpose()?,
            max_refinements: config.max_refinements,
            max_segments: config.max_segments,
            out_of_range_mode,
        };
        let inner = Path::from_waypoints_fitting_view(waypoints.as_view(), smoothing)
            .map_err(|error| error.to_string())?;

        Ok(Box::new(PathHandle {
            inner: Arc::new(inner),
        }))
    })
}

/// Build a Rust path from a C++ batch evaluator up to second order.
///
/// The callback object is moved into Rust and becomes owned by the resulting
/// path. `s_min < s_max` validation is delegated to the Rust path constructor.
fn path_from_evaluator_2nd(
    evaluator: UniquePtr<ffi::CppPathEvaluator2nd>,
    s_min: f64,
    s_max: f64,
) -> Result<Box<PathHandle>, String> {
    catch_bridge_panic(|| {
        if evaluator.is_null() {
            return Err("path_from_evaluator_2nd: evaluator is null".into());
        }
        let dim = evaluator.dim();
        let evaluator = CppEvaluator2nd {
            inner: evaluator,
            dim,
        };
        let inner =
            Path::from_evaluator_2nd(evaluator, s_min, s_max).map_err(|error| error.to_string())?;

        Ok(Box::new(PathHandle {
            inner: Arc::new(inner),
        }))
    })
}

/// Build a Rust path from a C++ batch evaluator up to third order.
///
/// A third-order evaluator also satisfies second-order path requests.
fn path_from_evaluator_3rd(
    evaluator: UniquePtr<ffi::CppPathEvaluator3rd>,
    s_min: f64,
    s_max: f64,
) -> Result<Box<PathHandle>, String> {
    catch_bridge_panic(|| {
        if evaluator.is_null() {
            return Err("path_from_evaluator_3rd: evaluator is null".into());
        }
        let dim = evaluator.dim();
        let evaluator = CppEvaluator3rd {
            inner: evaluator,
            dim,
        };
        let inner =
            Path::from_evaluator_3rd(evaluator, s_min, s_max).map_err(|error| error.to_string())?;

        Ok(Box::new(PathHandle {
            inner: Arc::new(inner),
        }))
    })
}

/// Build an exact straight-line path from `start` to `end` on
/// `[s_min, s_max]`.
fn path_from_line_segment(
    start: &[f64],
    end: &[f64],
    s_min: f64,
    s_max: f64,
    out_of_range_mode: u8,
) -> Result<Box<PathHandle>, String> {
    catch_bridge_panic(|| {
        let out_of_range_mode = match out_of_range_mode {
            0 => OutOfRangeMode::Error,
            1 => OutOfRangeMode::Clamp,
            other => {
                return Err(format!(
                    "path_from_line_segment: unsupported out_of_range_mode {other}"
                ));
            }
        };
        let inner = Path::from_line_segment(start, end, s_min, s_max, out_of_range_mode)
            .map_err(|error| error.to_string())?;
        Ok(Box::new(PathHandle {
            inner: Arc::new(inner),
        }))
    })
}

/// Split a polyline, one waypoint per column, into exact straight-line
/// paths, one per leg.
fn path_from_polyline_legs(
    data: &[f64],
    desc: ffi::MatrixDescriptor,
) -> Result<Box<PathList>, String> {
    catch_bridge_panic(|| {
        let waypoints = matrix_from_bridge("path_from_polyline_legs: waypoints", data, desc)?;
        let legs = Path::from_polyline_legs(&waypoints).map_err(|error| error.to_string())?;
        let mut paths = Vec::new();
        paths
            .try_reserve_exact(legs.len())
            .map_err(|_| "path_from_polyline_legs: cannot allocate the list of paths".to_string())?;
        paths.extend(legs.into_iter().map(Arc::new));
        Ok(Box::new(PathList { paths }))
    })
}

/// Paths in order, shared with the `copp::Path` objects they come from.
pub struct PathList {
    paths: Vec<Arc<Path>>,
}

impl PathList {
    /// Number of paths.
    fn len(&self) -> usize {
        self.paths.len()
    }

    /// The path at `index`, shared.
    fn get(&self, index: usize) -> Result<Box<PathHandle>, String> {
        self.paths
            .get(index)
            .map(|path| {
                Box::new(PathHandle {
                    inner: Arc::clone(path),
                })
            })
            .ok_or_else(|| {
                format!(
                    "PathList: index {index} is out of range for {} paths",
                    self.paths.len()
                )
            })
    }
}

/// Check the dimension of a robot created from C++.
fn check_robot_dim(dim: usize) -> Result<(), String> {
    if dim == 0 {
        return Err("Robot: `dim` must be positive".into());
    }
    if dim > MAX_BRIDGE_ROBOT_DIM {
        return Err(format!(
            "Robot: `dim` ({dim}) exceeds maximum supported dimension ({MAX_BRIDGE_ROBOT_DIM})"
        ));
    }
    Ok(())
}

/// Construct a robot handle with `dim` joints and no dynamics.
fn robot_new(dim: usize) -> Result<Box<RobotHandle>, String> {
    catch_bridge_panic(|| {
        check_robot_dim(dim)?;
        let robot = Robot::new(dim).map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(RobotHandle::new(robot, false)))
    })
}

/// Construct a robot handle whose dynamics call a C++ inverse-dynamics
/// callback.
///
/// The callback dimension is read once and becomes the robot dimension. The
/// dynamics stay fixed for the life of the robot.
fn robot_new_with_inverse_dynamics(
    inverse_dynamics: UniquePtr<ffi::CppInverseDynamics>,
) -> Result<Box<RobotHandle>, String> {
    catch_bridge_panic(|| {
        if inverse_dynamics.is_null() {
            return Err("Robot: inverse_dynamics callback is null".into());
        }
        let dim = inverse_dynamics.dim();
        check_robot_dim(dim)?;
        let dynamics = CppDynamics {
            inner: inverse_dynamics,
            dim,
        };
        let robot = Robot::new(dim)
            .and_then(|robot| robot.with_dynamics(dynamics))
            .map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(RobotHandle::new(robot, true)))
    })
}

/// Error of `with_dynamics` on a robot whose model a path instance shares.
const DYNAMICS_AFTER_INSTANCE: &str = "Robot::with_dynamics: a path instance of the robot exists; attach the dynamics of a robot before its first path instance";

/// Give the robot of `robot` the dynamics of a C++ inverse-dynamics callback,
/// in place of those it has.
///
/// The model moves into the new handle, so its id and its spaces stay, and
/// the space handles and limit sets of the robot remain valid. The old handle
/// is released also when the call fails.
// The bridge passes an opaque handle by value only as a `Box`.
#[allow(clippy::boxed_local)]
fn robot_with_inverse_dynamics(
    robot: Box<RobotHandle>,
    inverse_dynamics: UniquePtr<ffi::CppInverseDynamics>,
) -> Result<Box<RobotHandle>, String> {
    catch_bridge_panic(|| {
        let model = robot.model;
        let model = Arc::try_unwrap(model).map_err(|_| DYNAMICS_AFTER_INSTANCE.to_string())?;
        if inverse_dynamics.is_null() {
            return Err("Robot: inverse_dynamics callback is null".into());
        }
        let dim = inverse_dynamics.dim();
        let dynamics = CppDynamics {
            inner: inverse_dynamics,
            dim,
        };
        let robot = model
            .with_dynamics(dynamics)
            .map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(RobotHandle::new(robot, true)))
    })
}

/// Give the robot of `robot` point masses of `dim` coordinates, `tau = ddq`,
/// in place of the dynamics it has.
///
/// As in `robot_with_inverse_dynamics`, the model moves into the new handle,
/// and the old handle is released also when the call fails.
// The bridge passes an opaque handle by value only as a `Box`.
#[allow(clippy::boxed_local)]
fn robot_with_point_mass(
    robot: Box<RobotHandle>,
    dim: usize,
) -> Result<Box<RobotHandle>, String> {
    catch_bridge_panic(|| {
        let model = robot.model;
        let model = Arc::try_unwrap(model).map_err(|_| DYNAMICS_AFTER_INSTANCE.to_string())?;
        let robot = model
            .with_dynamics(PointMass::new(dim))
            .map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(RobotHandle::new(robot, true)))
    })
}

/// Construct an empty `LimitsBridge`: no field set.
fn limits_new() -> Box<LimitsBridge> {
    Box::new(LimitsBridge {
        bounds: Default::default(),
    })
}

/// Station capacity of bare constraint rows created with `capacity == 0`.
const DEFAULT_CONSTRAINTS_CAPACITY: usize = 1000;

/// Construct empty constraint rows with room for `capacity` stations.
///
/// `capacity == 0` selects the default; the rows grow as needed either way.
fn constraints_new(capacity: usize) -> Result<Box<RowsHandle>, String> {
    catch_bridge_panic(|| {
        let capacity = if capacity == 0 {
            DEFAULT_CONSTRAINTS_CAPACITY
        } else {
            capacity
        };
        let constraints =
            Constraints::with_capacity(capacity).map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(RowsHandle::new(constraints)))
    })
}

/// The handle of `space`, as C++ stores it.
fn space_to_bridge(space: Space) -> ffi::SpaceBridge {
    let (robot, index, components) = space.to_parts();
    ffi::SpaceBridge {
        robot,
        index,
        components,
    }
}

/// The space that a C++ handle names. `config` is the configuration space of
/// the robot at hand.
///
/// A handle of another robot converts as it is, and the core rejects it by the
/// id of its robot. A handle of this robot must name one of its spaces. The
/// handle that C++ constructs by default has the robot id `0` and names no
/// space.
fn space_from_bridge(config: Space, space: ffi::SpaceBridge) -> Result<Space, String> {
    if space.robot == 0 {
        return Err(
            "the space handle names no space: get one from a robot, for example Robot::config"
                .into(),
        );
    }
    let handle = Space::from_parts(space.robot, space.index, space.components);
    if config.check_same_robot(handle, "Space").is_ok() && handle != config {
        return Err("the space handle does not name a space of this robot".into());
    }
    Ok(handle)
}

/// Path derivatives from bridged matrix views, one column per station.
#[allow(clippy::too_many_arguments)]
fn derivatives_from_bridge(
    q_data: &[f64],
    q_desc: ffi::MatrixDescriptor,
    dq_data: &[f64],
    dq_desc: ffi::MatrixDescriptor,
    ddq_data: &[f64],
    ddq_desc: ffi::MatrixDescriptor,
    has_dddq: bool,
    dddq_data: &[f64],
    dddq_desc: ffi::MatrixDescriptor,
) -> Result<PathDerivatives, String> {
    let q = matrix_from_bridge("q", q_data, q_desc)?;
    let dq = matrix_from_bridge("dq", dq_data, dq_desc)?;
    let ddq = matrix_from_bridge("ddq", ddq_data, ddq_desc)?;
    let dddq = if has_dddq {
        Some(matrix_from_bridge("dddq", dddq_data, dddq_desc)?)
    } else {
        None
    };
    Ok(PathDerivatives {
        q,
        dq: Some(dq),
        ddq: Some(ddq),
        dddq,
    })
}

/// Format a [`CoppError`](crate::diag::CoppError) for transport across `cxx` to C++.
///
/// `bindings/cpp/include/copp/core.hpp::detail::status_from_bridge_message`
/// classifies the returned text into `copp::Status`:
/// - `CoppError::Infeasible` (`"... reported an infeasibility: ..."`) -> `Status::infeasible`
/// - `CoppError::Unbounded` (`"... reported an unboundedness: ..."`) -> `Status::unbounded`
/// - `CoppError::ClarabelSolverError` / `ClarabelSolverStatus` / `Other` -> `Status::solver_error`
/// - All other validation/model errors -> `Status::invalid_input`
fn copp_error_to_bridge_message(error: crate::diag::CoppError) -> String {
    error.to_string()
}

/// Compute second-order segment profile `b` from node profile `a`.
fn a_to_b_topp2(s: &[f64], a: &[f64]) -> Result<Box<VecF64Result>, String> {
    catch_bridge_panic(|| {
        let values =
            crate::solver::topp2_ra::a_to_b_topp2(s, a).map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(VecF64Result { values }))
    })
}

/// Sample `s(t)` on a generated uniform time grid for a TOPP2 profile.
fn t_to_s_topp2_uniform(
    s: &[f64],
    a: &[f64],
    t_s: &[f64],
    t0: f64,
    dt: f64,
    include_final: bool,
) -> Result<Box<VecF64Result>, String> {
    catch_bridge_panic(|| {
        let values = crate::solver::topp2_ra::t_to_s_topp2(
            s,
            a,
            t_s,
            InterpolationMode::UniformTimeGrid(t0, dt, include_final),
        )
        .map_err(|error| error.to_string())?;
        Ok(Box::new(VecF64Result { values }))
    })
}

/// Sample `s(t)` at explicit query times for a TOPP2 profile.
fn t_to_s_topp2_samples(
    s: &[f64],
    a: &[f64],
    t_s: &[f64],
    t_sample: &[f64],
) -> Result<Box<VecF64Result>, String> {
    catch_bridge_panic(|| {
        let values = crate::solver::topp2_ra::t_to_s_topp2(
            s,
            a,
            t_s,
            InterpolationMode::NonUniformTimeGrid(t_sample),
        )
        .map_err(|error| error.to_string())?;
        Ok(Box::new(VecF64Result { values }))
    })
}

/// Compute cumulative time profile `t(s)` from a TOPP3/COPP3 profile.
fn s_to_t_topp3(
    s: &[f64],
    a: &[f64],
    b: &[f64],
    num_stationary_start: usize,
    num_stationary_end: usize,
    t0: f64,
) -> Box<TimeProfile2Result> {
    match catch_bridge_panic(|| {
        crate::copp::copp3::stable::basic::s_to_t_topp3(
            s,
            (a, b, (num_stationary_start, num_stationary_end)),
            t0,
        )
        .map_err(|error| error.to_string())
    }) {
        Ok((t_final, t_s)) => Box::new(TimeProfile2Result {
            ok: true,
            message: String::new(),
            t_final,
            t_s,
        }),
        Err(message) => Box::new(TimeProfile2Result {
            ok: false,
            message,
            t_final: f64::NAN,
            t_s: Vec::new(),
        }),
    }
}

/// Attempt local repairs of interpolated `a(s)` in place.
///
/// Returns `Ok(false)` if any attempted repair reported a failure.
/// Invalid input (lengths, finiteness, ordering) is an error.
fn force_positive_a_3rd(
    s: &[f64],
    a: &mut [f64],
    b: &mut [f64],
    num_stationary_start: usize,
    num_stationary_end: usize,
    a_min: f64,
) -> Result<bool, String> {
    catch_bridge_panic(|| {
        crate::solver::topp3_socp::force_positive_a(
            (a, b, (num_stationary_start, num_stationary_end)),
            s,
            a_min,
        )
        .map_err(|error| error.to_string())
    })
}

/// Sample `s(t)` on a generated uniform time grid for a TOPP3/COPP3 profile.
fn t_to_s_topp3_uniform(
    s: &[f64],
    a: &[f64],
    b: &[f64],
    num_stationary_start: usize,
    num_stationary_end: usize,
    t_s: &[f64],
    t0: f64,
    dt: f64,
    include_final: bool,
) -> Result<Box<VecF64Result>, String> {
    catch_bridge_panic(|| {
        let values = crate::copp::copp3::stable::basic::t_to_s_topp3(
            s,
            (a, b, (num_stationary_start, num_stationary_end)),
            t_s,
            InterpolationMode::UniformTimeGrid(t0, dt, include_final),
        )
        .map_err(|error| error.to_string())?;
        Ok(Box::new(VecF64Result { values }))
    })
}

/// Sample `s(t)` at explicit query times for a TOPP3/COPP3 profile.
fn t_to_s_topp3_samples(
    s: &[f64],
    a: &[f64],
    b: &[f64],
    num_stationary_start: usize,
    num_stationary_end: usize,
    t_s: &[f64],
    t_sample: &[f64],
) -> Result<Box<VecF64Result>, String> {
    catch_bridge_panic(|| {
        let values = crate::copp::copp3::stable::basic::t_to_s_topp3(
            s,
            (a, b, (num_stationary_start, num_stationary_end)),
            t_s,
            InterpolationMode::NonUniformTimeGrid(t_sample),
        )
        .map_err(|error| error.to_string())?;
        Ok(Box::new(VecF64Result { values }))
    })
}

/// Convert an internal C++ matrix descriptor plus data slice into an owned
/// column-major nalgebra matrix.
///
/// The public C++ API accepts both column-major and row-major views, with
/// optional leading dimension. The Rust algorithms operate on nalgebra views, so
/// the bridge normalizes user memory into owned column-major `DMatrix` values at
/// the boundary. This keeps the generated `cxx` signature simple and prevents
/// Rust from borrowing strided C++ memory beyond the bridge call.
/// Reconstruct an owned nalgebra matrix from C++ matrix-view metadata.
///
/// # Inputs
/// `data` is the raw backing span described by `desc`. Column-major inputs can
/// be copied with stride-aware column slices; row-major inputs are transposed
/// element-by-element into nalgebra's column-major storage.
///
/// # Errors
/// Returns a string error when the descriptor is empty where a matrix is
/// required, has an invalid leading dimension, uses an unknown layout id, or
/// points past the provided slice.
fn matrix_from_bridge(
    name: &str,
    data: &[f64],
    desc: ffi::MatrixDescriptor,
) -> Result<DMatrix<f64>, String> {
    if desc.rows == 0 || desc.cols == 0 {
        return Ok(DMatrix::zeros(desc.rows, desc.cols));
    }

    let minimum_leading_dim = match desc.layout {
        0 => desc.rows,
        1 => desc.cols,
        other => {
            return Err(format!(
                "{name}: unsupported matrix layout id {other}; expected 0 or 1"
            ));
        }
    };
    if desc.leading_dim < minimum_leading_dim {
        return Err(format!(
            "{name}: leading_dim {} is smaller than required minimum {}",
            desc.leading_dim, minimum_leading_dim
        ));
    }

    let total_elems = desc
        .rows
        .checked_mul(desc.cols)
        .filter(|&count| count <= MAX_BRIDGE_MATRIX_ELEMS)
        .ok_or_else(|| format!("{name}: matrix dimensions overflow"))?;
    let required_len = match desc.layout {
        0 => desc
            .leading_dim
            .checked_mul(desc.cols - 1)
            .and_then(|prefix| prefix.checked_add(desc.rows)),
        1 => desc
            .leading_dim
            .checked_mul(desc.rows - 1)
            .and_then(|prefix| prefix.checked_add(desc.cols)),
        _ => unreachable!("layout checked above"),
    }
    .ok_or_else(|| format!("{name}: matrix view size overflow"))?;
    if data.len() < required_len {
        return Err(format!(
            "{name}: matrix data length {} is shorter than required {}",
            data.len(),
            required_len
        ));
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(total_elems)
        .map_err(|_| format!("{name}: matrix allocation failed"))?;
    if desc.layout == 0 {
        for col in 0..desc.cols {
            let start = col * desc.leading_dim;
            values.extend_from_slice(&data[start..start + desc.rows]);
        }
    } else {
        for col in 0..desc.cols {
            for row in 0..desc.rows {
                values.push(data[col + row * desc.leading_dim]);
            }
        }
    }
    Ok(DMatrix::from_vec(desc.rows, desc.cols, values))
}

/// Convert the private bridge verbosity id into Rust diagnostics verbosity.
/// Convert the private bridge verbosity enum into Rust diagnostics verbosity.
fn verbosity_from_bridge(verbosity: u8) -> Result<Verbosity, String> {
    match verbosity {
        0 => Ok(Verbosity::Silent),
        1 => Ok(Verbosity::Summary),
        2 => Ok(Verbosity::Debug),
        3 => Ok(Verbosity::Trace),
        other => Err(format!("unsupported verbosity id {other}")),
    }
}

/// Build validated Rust reach-set/TOPP2-RA options from C++ plain fields.
/// Convert TOPP2 option scalars from C++ into the Rust builder type.
fn reach_set2_options_from_bridge(
    lp_feas_tol: f64,
    a_cmp_abs_tol: f64,
    a_cmp_rel_tol: f64,
    verbosity: u8,
) -> Result<crate::solver::topp2_ra::ReachSet2Options, String> {
    crate::solver::topp2_ra::ReachSet2OptionsBuilder::new()
        .lp_feas_tol(lp_feas_tol)
        .a_cmp_abs_tol(a_cmp_abs_tol)
        .a_cmp_rel_tol(a_cmp_rel_tol)
        .verbosity(verbosity_from_bridge(verbosity)?)
        .build()
        .map_err(|error| error.to_string())
}

/// Select the third-order linearization mode from the C++ `b_linearization`.
///
/// An empty slice keeps `LinearizationModeTopp3::Direct`. A non-empty slice
/// selects `GivenFeasibleAdaptive`; the Rust problem builders reject a
/// `b_linearization` whose length differs from `a_linearization`.
fn linearization_mode_from_bridge(
    b_linearization: &[f64],
) -> crate::solver::topp3_lp::LinearizationModeTopp3<'_> {
    if b_linearization.is_empty() {
        return crate::solver::topp3_lp::LinearizationModeTopp3::Direct;
    }
    crate::solver::topp3_lp::LinearizationModeTopp3::GivenFeasibleAdaptive(b_linearization)
}

fn direct_solve_method_to_bridge(settings: &DefaultSettings<f64>) -> u8 {
    match settings.direct_solve_method.as_str() {
        "qdldl" => 1,
        "faer" => 2,
        "mkl" => 3,
        "panua" => 4,
        _ => 0,
    }
}

fn direct_solve_method_from_bridge(method: u8) -> Result<String, String> {
    match method {
        0 => Ok("auto".to_owned()),
        1 => Ok("qdldl".to_owned()),
        2 => Ok("faer".to_owned()),
        3 => Ok("mkl".to_owned()),
        4 => Ok("panua".to_owned()),
        other => Err(format!(
            "unsupported Clarabel direct solve method id {other}"
        )),
    }
}

fn solver_status_to_bridge(status: SolverStatus) -> u8 {
    match status {
        SolverStatus::Unsolved => 0,
        SolverStatus::Solved => 1,
        SolverStatus::PrimalInfeasible => 2,
        SolverStatus::DualInfeasible => 3,
        SolverStatus::AlmostSolved => 4,
        SolverStatus::AlmostPrimalInfeasible => 5,
        SolverStatus::AlmostDualInfeasible => 6,
        SolverStatus::MaxIterations => 7,
        SolverStatus::MaxTime => 8,
        SolverStatus::NumericalError => 9,
        SolverStatus::InsufficientProgress => 10,
        SolverStatus::CallbackTerminated => 11,
    }
}

fn linear_solver_info_to_bridge(info: LinearSolverInfo) -> ffi::LinearSolverInfoBridge {
    let method = match info.name.as_str() {
        "qdldl" => 1,
        "faer" => 2,
        "mkl" => 3,
        "panua" => 4,
        _ => 0,
    };
    ffi::LinearSolverInfoBridge {
        method,
        threads: info.threads,
        direct: info.direct,
        nnz_a: info.nnzA,
        nnz_l: info.nnzL,
    }
}

fn clarabel_settings_to_bridge(settings: &DefaultSettings<f64>) -> ffi::ClarabelSettingsBridge {
    ffi::ClarabelSettingsBridge {
        max_iter: settings.max_iter,
        time_limit: settings.time_limit,
        verbose: settings.verbose,
        max_step_fraction: settings.max_step_fraction,
        tol_gap_abs: settings.tol_gap_abs,
        tol_gap_rel: settings.tol_gap_rel,
        tol_feas: settings.tol_feas,
        tol_infeas_abs: settings.tol_infeas_abs,
        tol_infeas_rel: settings.tol_infeas_rel,
        tol_ktratio: settings.tol_ktratio,
        reduced_tol_gap_abs: settings.reduced_tol_gap_abs,
        reduced_tol_gap_rel: settings.reduced_tol_gap_rel,
        reduced_tol_feas: settings.reduced_tol_feas,
        reduced_tol_infeas_abs: settings.reduced_tol_infeas_abs,
        reduced_tol_infeas_rel: settings.reduced_tol_infeas_rel,
        reduced_tol_ktratio: settings.reduced_tol_ktratio,
        equilibrate_enable: settings.equilibrate_enable,
        equilibrate_max_iter: settings.equilibrate_max_iter,
        equilibrate_min_scaling: settings.equilibrate_min_scaling,
        equilibrate_max_scaling: settings.equilibrate_max_scaling,
        linesearch_backtrack_step: settings.linesearch_backtrack_step,
        min_switch_step_length: settings.min_switch_step_length,
        min_terminate_step_length: settings.min_terminate_step_length,
        max_threads: settings.max_threads,
        direct_kkt_solver: settings.direct_kkt_solver,
        direct_solve_method: direct_solve_method_to_bridge(settings),
        static_regularization_enable: settings.static_regularization_enable,
        static_regularization_constant: settings.static_regularization_constant,
        static_regularization_proportional: settings.static_regularization_proportional,
        dynamic_regularization_enable: settings.dynamic_regularization_enable,
        dynamic_regularization_eps: settings.dynamic_regularization_eps,
        dynamic_regularization_delta: settings.dynamic_regularization_delta,
        iterative_refinement_enable: settings.iterative_refinement_enable,
        iterative_refinement_reltol: settings.iterative_refinement_reltol,
        iterative_refinement_abstol: settings.iterative_refinement_abstol,
        iterative_refinement_max_iter: settings.iterative_refinement_max_iter,
        iterative_refinement_stop_ratio: settings.iterative_refinement_stop_ratio,
        presolve_enable: settings.presolve_enable,
        input_sparse_dropzeros: settings.input_sparse_dropzeros,
    }
}

fn clarabel_settings_from_bridge(
    settings: ffi::ClarabelSettingsBridge,
) -> Result<DefaultSettings<f64>, String> {
    Ok(DefaultSettings::<f64> {
        max_iter: settings.max_iter,
        time_limit: settings.time_limit,
        verbose: settings.verbose,
        max_step_fraction: settings.max_step_fraction,
        tol_gap_abs: settings.tol_gap_abs,
        tol_gap_rel: settings.tol_gap_rel,
        tol_feas: settings.tol_feas,
        tol_infeas_abs: settings.tol_infeas_abs,
        tol_infeas_rel: settings.tol_infeas_rel,
        tol_ktratio: settings.tol_ktratio,
        reduced_tol_gap_abs: settings.reduced_tol_gap_abs,
        reduced_tol_gap_rel: settings.reduced_tol_gap_rel,
        reduced_tol_feas: settings.reduced_tol_feas,
        reduced_tol_infeas_abs: settings.reduced_tol_infeas_abs,
        reduced_tol_infeas_rel: settings.reduced_tol_infeas_rel,
        reduced_tol_ktratio: settings.reduced_tol_ktratio,
        equilibrate_enable: settings.equilibrate_enable,
        equilibrate_max_iter: settings.equilibrate_max_iter,
        equilibrate_min_scaling: settings.equilibrate_min_scaling,
        equilibrate_max_scaling: settings.equilibrate_max_scaling,
        linesearch_backtrack_step: settings.linesearch_backtrack_step,
        min_switch_step_length: settings.min_switch_step_length,
        min_terminate_step_length: settings.min_terminate_step_length,
        max_threads: settings.max_threads,
        direct_kkt_solver: settings.direct_kkt_solver,
        direct_solve_method: direct_solve_method_from_bridge(settings.direct_solve_method)?,
        static_regularization_enable: settings.static_regularization_enable,
        static_regularization_constant: settings.static_regularization_constant,
        static_regularization_proportional: settings.static_regularization_proportional,
        dynamic_regularization_enable: settings.dynamic_regularization_enable,
        dynamic_regularization_eps: settings.dynamic_regularization_eps,
        dynamic_regularization_delta: settings.dynamic_regularization_delta,
        iterative_refinement_enable: settings.iterative_refinement_enable,
        iterative_refinement_reltol: settings.iterative_refinement_reltol,
        iterative_refinement_abstol: settings.iterative_refinement_abstol,
        iterative_refinement_max_iter: settings.iterative_refinement_max_iter,
        iterative_refinement_stop_ratio: settings.iterative_refinement_stop_ratio,
        presolve_enable: settings.presolve_enable,
        input_sparse_dropzeros: settings.input_sparse_dropzeros,
    })
}

fn clarabel_options_to_bridge(
    options: &crate::copp::ClarabelOptions,
) -> ffi::ClarabelOptionsBridge {
    ffi::ClarabelOptionsBridge {
        verbosity: options.verbosity() as u8,
        allow_almost_solved: options.is_allow(SolverStatus::AlmostSolved),
        allow_max_iterations: options.is_allow(SolverStatus::MaxIterations),
        allow_max_time: options.is_allow(SolverStatus::MaxTime),
        allow_callback_terminated: options.is_allow(SolverStatus::CallbackTerminated),
        allow_insufficient_progress: options.is_allow(SolverStatus::InsufficientProgress),
        clarabel_settings: clarabel_settings_to_bridge(options.clarabel_settings()),
    }
}

fn clarabel_options_from_bridge(
    options: ffi::ClarabelOptionsBridge,
) -> Result<crate::copp::ClarabelOptions, String> {
    let ffi::ClarabelOptionsBridge {
        verbosity,
        allow_almost_solved,
        allow_max_iterations,
        allow_max_time,
        allow_callback_terminated,
        allow_insufficient_progress,
        clarabel_settings,
    } = options;

    ClarabelOptionsBuilder::with_clarabel_setting(clarabel_settings_from_bridge(clarabel_settings)?)
        .verbosity(verbosity_from_bridge(verbosity)?)
        .allow_almost_solved(allow_almost_solved)
        .allow_max_iterations(allow_max_iterations)
        .allow_max_time(allow_max_time)
        .allow_callback_terminated(allow_callback_terminated)
        .allow_insufficient_progress(allow_insufficient_progress)
        .build()
        .map_err(|error| error.to_string())
}

/// Borrow one objective payload slice from the flattened C++ objective buffer.
///
/// Objectives with vector parameters store all vectors in one contiguous C++
/// array. Each [`ObjectiveDescriptor`] carries offsets/lengths into that array.
/// This helper centralizes bounds checking so solver constructors report clear
/// bridge errors instead of panicking.
fn objective_data_slice<'a>(
    data: &'a [f64],
    offset: usize,
    len: usize,
    name: &str,
) -> Result<&'a [f64], String> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| format!("{name}: objective data range overflow"))?;
    data.get(offset..end).ok_or_else(|| {
        format!(
            "{name}: objective data range [{offset}, {end}) exceeds data length {}",
            data.len()
        )
    })
}

/// Reconstruct Rust [`CoppObjective`] values from compact C++ descriptors.
///
/// Validation that depends on robot dimension or station count is left to Rust
/// solver problem constructors, exactly as in the native Rust API.
fn objectives_from_bridge<'a>(
    objectives: &'a [ffi::ObjectiveDescriptor],
    data: &'a [f64],
) -> Result<Vec<CoppObjective<'a>>, String> {
    objectives
        .iter()
        .enumerate()
        .map(|(i, objective)| match objective.kind {
            0 => Ok(CoppObjective::Time(objective.weight)),
            1 => {
                let alpha = objective_data_slice(
                    data,
                    objective.first_offset,
                    objective.first_len,
                    "Linear.alpha",
                )?;
                let beta = objective_data_slice(
                    data,
                    objective.second_offset,
                    objective.second_len,
                    "Linear.beta",
                )?;
                Ok(CoppObjective::Linear(objective.weight, alpha, beta))
            }
            2 => {
                let normalize = objective_data_slice(
                    data,
                    objective.first_offset,
                    objective.first_len,
                    "ThermalEnergy.normalize",
                )?;
                Ok(CoppObjective::ThermalEnergy(objective.weight, normalize))
            }
            3 => {
                let normalize = objective_data_slice(
                    data,
                    objective.first_offset,
                    objective.first_len,
                    "TotalVariationTorque.normalize",
                )?;
                Ok(CoppObjective::TotalVariationTorque(
                    objective.weight,
                    normalize,
                ))
            }
            other => Err(format!(
                "objectives[{i}]: unsupported objective kind {other}"
            )),
        })
        .collect()
}

fn copp2_result_from_solution(
    a: Option<Vec<f64>>,
    solution: DefaultSolution<f64>,
    linsolver: LinearSolverInfo,
    objective_breakdown: Option<(f64, Vec<f64>)>,
) -> Copp2SocpResult {
    let DefaultSolution {
        x,
        z,
        s,
        status,
        obj_val,
        obj_val_dual,
        solve_time,
        iterations,
        r_prim,
        r_dual,
    } = solution;
    let (objective_value, objective_terms) = match objective_breakdown {
        Some((value, terms)) => (Some(value), terms),
        None => (None, Vec::new()),
    };

    Copp2SocpResult {
        a,
        x,
        z,
        s,
        solver_status: solver_status_to_bridge(status),
        obj_val,
        obj_val_dual,
        solve_time,
        iterations,
        r_prim,
        r_dual,
        linsolver: linear_solver_info_to_bridge(linsolver),
        objective_value,
        objective_terms,
    }
}

fn topp3_problem_info_from_parts(
    idx_s_start: usize,
    s_len: usize,
    num_stationary: (usize, usize),
) -> Result<ffi::Topp3ProblemInfoBridge, String> {
    let idx_s_final = idx_s_start
        .checked_add(s_len.saturating_sub(1))
        .ok_or_else(|| "TOPP3 problem: idx_s_final overflow".to_owned())?;
    Ok(ffi::Topp3ProblemInfoBridge {
        s_len,
        idx_s_final,
        num_stationary_start: num_stationary.0,
        num_stationary_end: num_stationary.1,
    })
}

fn topp3_result_from_solution(
    profile: Option<crate::copp::copp3::Topp3Profile>,
    solution: DefaultSolution<f64>,
    linsolver: LinearSolverInfo,
    objective_breakdown: Option<(f64, Vec<f64>)>,
) -> Topp3SolverResult {
    let DefaultSolution {
        x,
        z,
        s,
        status,
        obj_val,
        obj_val_dual,
        solve_time,
        iterations,
        r_prim,
        r_dual,
    } = solution;
    let (objective_value, objective_terms) = match objective_breakdown {
        Some((value, terms)) => (Some(value), terms),
        None => (None, Vec::new()),
    };

    Topp3SolverResult {
        profile: profile.map(Profile3rdResult::from),
        x,
        z,
        s,
        solver_status: solver_status_to_bridge(status),
        obj_val,
        obj_val_dual,
        solve_time,
        iterations,
        r_prim,
        r_dual,
        linsolver: linear_solver_info_to_bridge(linsolver),
        objective_value,
        objective_terms,
    }
}

fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

fn clarabel_default_settings() -> ffi::ClarabelSettingsBridge {
    let options = ClarabelOptionsBuilder::new()
        .build()
        .expect("default Clarabel options should be valid");
    clarabel_settings_to_bridge(options.clarabel_settings())
}

fn clarabel_default_options() -> ffi::ClarabelOptionsBridge {
    let options = ClarabelOptionsBuilder::new()
        .build()
        .expect("default Clarabel options should be valid");
    clarabel_options_to_bridge(&options)
}

fn s_to_t_topp2(s: &[f64], a: &[f64], t0: f64) -> Box<TimeProfile2Result> {
    match catch_bridge_panic(|| {
        crate::solver::topp2_ra::s_to_t_topp2(s, a, t0).map_err(|error| error.to_string())
    }) {
        Ok((t_final, t_s)) => Box::new(TimeProfile2Result {
            ok: true,
            message: String::new(),
            t_final,
            t_s,
        }),
        Err(message) => Box::new(TimeProfile2Result {
            ok: false,
            message,
            t_final: f64::NAN,
            t_s: Vec::new(),
        }),
    }
}

impl PathHandle {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn s_min(&self) -> f64 {
        self.inner.s_range().0
    }

    fn s_max(&self) -> f64 {
        self.inner.s_range().1
    }

    fn evaluate_q(&self, s: &[f64]) -> Result<Box<PathEvalQResult>, String> {
        catch_bridge_panic(|| {
            let out = self
                .inner
                .evaluate_q(s)
                .map_err(|error| error.to_string())?;
            Ok(Box::new(PathEvalQResult {
                q: out.q.data.into(),
            }))
        })
    }

    fn evaluate_up_to_2nd(&self, s: &[f64]) -> Result<Box<PathEval2Result>, String> {
        catch_bridge_panic(|| {
            let out = self
                .inner
                .evaluate_up_to_2nd(s)
                .map_err(|error| error.to_string())?;
            let dq = out
                .dq
                .ok_or_else(|| "evaluate_up_to_2nd: Rust path did not return dq".to_string())?;
            let ddq = out
                .ddq
                .ok_or_else(|| "evaluate_up_to_2nd: Rust path did not return ddq".to_string())?;
            Ok(Box::new(PathEval2Result {
                q: out.q.data.into(),
                dq: dq.data.into(),
                ddq: ddq.data.into(),
            }))
        })
    }

    fn evaluate_up_to_3rd(&self, s: &[f64]) -> Result<Box<PathEval3Result>, String> {
        catch_bridge_panic(|| {
            let out = self
                .inner
                .evaluate_up_to_3rd(s)
                .map_err(|error| error.to_string())?;
            let dq = out
                .dq
                .ok_or_else(|| "evaluate_up_to_3rd: Rust path did not return dq".to_string())?;
            let ddq = out
                .ddq
                .ok_or_else(|| "evaluate_up_to_3rd: Rust path did not return ddq".to_string())?;
            let dddq = out
                .dddq
                .ok_or_else(|| "evaluate_up_to_3rd: Rust path did not return dddq".to_string())?;
            Ok(Box::new(PathEval3Result {
                q: out.q.data.into(),
                dq: dq.data.into(),
                ddq: ddq.data.into(),
                dddq: dddq.data.into(),
            }))
        })
    }

    fn smoothing_report(&self) -> Box<SmoothingReportResult> {
        Box::new(SmoothingReportResult {
            report: self.inner.smoothing_report().cloned(),
        })
    }
}

impl RobotHandle {
    fn new(robot: Robot, has_dynamics: bool) -> Self {
        Self {
            dim: robot.dim(),
            has_dynamics,
            model: Arc::new(robot),
        }
    }

    /// Return the number of joints.
    fn dim(&self) -> usize {
        self.dim
    }

    /// Return whether the robot calls C++ inverse dynamics.
    fn has_inverse_dynamics(&self) -> bool {
        self.has_dynamics
    }

    /// Return the configuration space.
    fn config(&self) -> ffi::SpaceBridge {
        space_to_bridge(self.model.config())
    }

    /// Put a path given in `space` on the stations `s`; the instance shares
    /// the robot model.
    fn track(
        &self,
        space: ffi::SpaceBridge,
        source: PathSource,
        s: &[f64],
    ) -> Result<Box<InstanceHandle>, String> {
        let model = &self.model;
        let space = space_from_bridge(model.config(), space)?;
        let instance = with_callback_scope(|| model.track_shared(space, source, s))?;
        Ok(Box::new(InstanceHandle {
            instance: Some(instance),
        }))
    }

    /// Put a continuous path on the stations `s`; the instance shares the
    /// robot model and the path.
    fn track_path(
        &self,
        space: ffi::SpaceBridge,
        path: &PathHandle,
        s: &[f64],
    ) -> Result<Box<InstanceHandle>, String> {
        catch_bridge_panic(|| {
            self.track(space, PathSource::Path(Arc::clone(&path.inner)), s)
        })
    }

    /// Put derivatives sampled at the stations `s` on a new path instance.
    #[allow(clippy::too_many_arguments)]
    fn track_derivatives(
        &self,
        space: ffi::SpaceBridge,
        q_data: &[f64],
        q_desc: ffi::MatrixDescriptor,
        dq_data: &[f64],
        dq_desc: ffi::MatrixDescriptor,
        ddq_data: &[f64],
        ddq_desc: ffi::MatrixDescriptor,
        has_dddq: bool,
        dddq_data: &[f64],
        dddq_desc: ffi::MatrixDescriptor,
        s: &[f64],
    ) -> Result<Box<InstanceHandle>, String> {
        catch_bridge_panic(|| {
            let source = derivatives_from_bridge(
                q_data, q_desc, dq_data, dq_desc, ddq_data, ddq_desc, has_dddq, dddq_data,
                dddq_desc,
            )?;
            self.track(space, source.into(), s)
        })
    }
}

/// Error of an operation on the empty instance handle.
const NO_INSTANCE: &str = "this operation needs a path instance";

/// Construct the empty instance handle: no path instance.
fn instance_none() -> Box<InstanceHandle> {
    Box::new(InstanceHandle { instance: None })
}

/// Number the stations of `instance` from `idx_s_start` on.
fn instance_with_idx_s_start(
    instance: Box<InstanceHandle>,
    idx_s_start: usize,
) -> Result<Box<InstanceHandle>, String> {
    catch_bridge_panic(|| {
        let instance = instance.instance.ok_or_else(|| NO_INSTANCE.to_string())?;
        let instance = instance
            .with_idx_s_start(idx_s_start)
            .map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(InstanceHandle {
            instance: Some(instance),
        }))
    })
}

/// Set the tolerance of the path regularity check of `instance` (`+inf`
/// skips the check).
fn instance_with_path_regularity_tol(
    instance: Box<InstanceHandle>,
    tol: f64,
) -> Result<Box<InstanceHandle>, String> {
    catch_bridge_panic(|| {
        let instance = instance.instance.ok_or_else(|| NO_INSTANCE.to_string())?;
        let instance = instance
            .with_path_regularity_tol(tol)
            .map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(InstanceHandle {
            instance: Some(instance),
        }))
    })
}

impl InstanceHandle {
    /// The path instance; an error on the empty handle.
    fn get(&self) -> Result<&PathInstance<'static>, String> {
        self.instance
            .as_ref()
            .ok_or_else(|| NO_INSTANCE.to_string())
    }

    /// Return the dimension of the robot.
    fn dim(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.get()?.robot().dim())
        })
    }

    /// Return the space the path is given in.
    fn source(&self) -> Result<ffi::SpaceBridge, String> {
        catch_bridge_panic(|| {
            Ok(space_to_bridge(self.get()?.source()))
        })
    }

    /// Borrow the path parameters of the stations.
    fn s(&self) -> Result<&[f64], String> {
        catch_bridge_panic(|| {
            Ok(self.get()?.s())
        })
    }

    /// Return the station id of the first station.
    fn idx_s_start(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.get()?.idx_s_start())
        })
    }

    /// Return the tolerance of the path regularity check.
    fn path_regularity_tol(&self) -> Result<f64, String> {
        catch_bridge_panic(|| {
            Ok(self.get()?.path_regularity_tol())
        })
    }

    /// Torque coefficients on the stations `idx_s_start..idx_s_start + len`.
    fn torque_coefficients(
        &self,
        idx_s_start: usize,
        len: usize,
    ) -> Result<Box<TorqueHandle>, String> {
        catch_bridge_panic(|| {
            let coefficients = self
                .get()?
                .torque_coefficients(idx_s_start, len)
                .map_err(copp_error_to_bridge_message)?;
            Ok(Box::new(TorqueHandle {
                coefficients: Some(coefficients),
            }))
        })
    }

    /// Evaluate the path in `space` at the parameters `s`.
    fn eval(&self, space: ffi::SpaceBridge, s: &[f64]) -> Result<Box<DerivativesResult>, String> {
        catch_bridge_panic(|| {
            let instance = self.get()?;
            let space = space_from_bridge(instance.robot().config(), space)?;
            let derivatives = with_callback_scope(|| instance.eval(space, s))?;
            DerivativesResult::from_derivatives(derivatives).map(Box::new)
        })
    }

    /// Check the path regularity on the stations
    /// `[idx_s_start, idx_s_start + s_len)` for `order` (`2` or `3`).
    fn check_path_regularity(
        &self,
        idx_s_start: usize,
        s_len: usize,
        order: u8,
        tol: f64,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.get()?
                .check_path_regularity(idx_s_start, s_len, order, tol)
                .map_err(copp_error_to_bridge_message)
        })
    }

    /// Turn `limits` into new constraint rows on every station.
    fn generate_constraints(&self, limits: &LimitSetHandle) -> Result<Box<RowsHandle>, String> {
        catch_bridge_panic(|| {
            let instance = self.get()?;
            let limits = limits.limits.read()?;
            let constraints = with_callback_scope(|| instance.generate_constraints(&limits))?;
            Ok(Box::new(RowsHandle::new(constraints)))
        })
    }
}

/// Construct a limit set without limits, for the paths of `robot`.
fn limit_set_new(robot: &RobotHandle) -> Box<LimitSetHandle> {
    Box::new(LimitSetHandle {
        config: robot.model.config(),
        limits: BorrowCell::new("LimitSet", LimitSet::new(&robot.model)),
    })
}

impl LimitSetHandle {
    /// Add kinematic limits on `space`.
    fn add_kinematic(
        &self,
        space: ffi::SpaceBridge,
        limits: Box<LimitsBridge>,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let limits = limits.into_kinematic()?;
            let space = space_from_bridge(self.config, space)?;
            self.limits
                .write()?
                .add_kinematic(space, limits)
                .map(|_| ())
                .map_err(copp_error_to_bridge_message)
        })
    }

    /// Add torque limits.
    fn add_dynamic(&self, limits: Box<LimitsBridge>) -> Result<(), String> {
        catch_bridge_panic(|| {
            let limits = limits.into_torque()?;
            self.limits
                .write()?
                .add_dynamic(limits)
                .map(|_| ())
                .map_err(copp_error_to_bridge_message)
        })
    }

    /// Return whether the set has no limits.
    fn is_empty(&self) -> Result<bool, String> {
        catch_bridge_panic(|| {
            Ok(self.limits.read()?.is_empty())
        })
    }

    /// Copy the set. Function bounds are shared with the copy.
    fn duplicate(&self) -> Result<Box<LimitSetHandle>, String> {
        catch_bridge_panic(|| {
            let limits = self.limits.read()?.clone();
            Ok(Box::new(LimitSetHandle {
                config: self.config,
                limits: BorrowCell::new("LimitSet", limits),
            }))
        })
    }
}

/// Construct the empty torque handle: no coefficients.
fn torque_none() -> Box<TorqueHandle> {
    Box::new(TorqueHandle { coefficients: None })
}

/// Torque coefficients from bridged matrix views, one column per station.
fn torque_coefficients_new(
    idx_s_start: usize,
    a_data: &[f64],
    a_desc: ffi::MatrixDescriptor,
    b_data: &[f64],
    b_desc: ffi::MatrixDescriptor,
    g_data: &[f64],
    g_desc: ffi::MatrixDescriptor,
) -> Result<Box<TorqueHandle>, String> {
    catch_bridge_panic(|| {
        let a = matrix_from_bridge("a", a_data, a_desc)?;
        let b = matrix_from_bridge("b", b_data, b_desc)?;
        let g = matrix_from_bridge("g", g_data, g_desc)?;
        let coefficients =
            TorqueCoefficients::new(idx_s_start, a, b, g).map_err(copp_error_to_bridge_message)?;
        Ok(Box::new(TorqueHandle {
            coefficients: Some(coefficients),
        }))
    })
}

impl TorqueHandle {
    /// Return the station id of the first column.
    fn idx_s_start(&self) -> usize {
        self.coefficients
            .as_ref()
            .map_or(0, TorqueCoefficients::idx_s_start)
    }

    /// Return the number of stations covered.
    fn len(&self) -> usize {
        self.coefficients.as_ref().map_or(0, TorqueCoefficients::len)
    }

    /// Return the number of joints.
    fn dim(&self) -> usize {
        self.coefficients.as_ref().map_or(0, TorqueCoefficients::dim)
    }

    /// Borrow the coefficients of `a` as a flat column-major matrix.
    fn a(&self) -> &[f64] {
        self.coefficients.as_ref().map_or(&[], |c| c.a().as_slice())
    }

    /// Borrow the coefficients of `b` as a flat column-major matrix.
    fn b(&self) -> &[f64] {
        self.coefficients.as_ref().map_or(&[], |c| c.b().as_slice())
    }

    /// Borrow the constant terms as a flat column-major matrix.
    fn g(&self) -> &[f64] {
        self.coefficients.as_ref().map_or(&[], |c| c.g().as_slice())
    }

    /// Copy the coefficients.
    fn duplicate(&self) -> Box<TorqueHandle> {
        Box::new(TorqueHandle {
            coefficients: self.coefficients.clone(),
        })
    }
}

impl LimitsBridge {
    /// The bound slot of `field` and `side`, with their names.
    fn slot(
        &mut self,
        field: u8,
        side: u8,
    ) -> Result<(&mut Option<Bound>, &'static str, &'static str), String> {
        let (field, side) = (usize::from(field), usize::from(side));
        let name = *LIMIT_FIELDS
            .get(field)
            .ok_or_else(|| format!("unsupported limit field id {field}"))?;
        let side_name = *LIMIT_SIDES
            .get(side)
            .ok_or_else(|| format!("unsupported bound side id {side}"))?;
        Ok((&mut self.bounds[field][side], name, side_name))
    }

    /// Set a constant bound: the same value for every component and station.
    fn set_constant(&mut self, field: u8, side: u8, value: f64) -> Result<(), String> {
        catch_bridge_panic(|| {
            *self.slot(field, side)?.0 = Some(Bound::Constant(value));
            Ok(())
        })
    }

    /// Set a per-component bound: one value per component.
    fn set_per_component(&mut self, field: u8, side: u8, values: &[f64]) -> Result<(), String> {
        catch_bridge_panic(|| {
            let (slot, name, _) = self.slot(field, side)?;
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(values.len())
                .map_err(|_| format!("{name}: bound allocation failed"))?;
            owned.extend_from_slice(values);
            *slot = Some(Bound::PerComponent(owned));
            Ok(())
        })
    }

    /// Set a per-station bound: one row per component and one column per
    /// station of a path instance.
    fn set_per_station(
        &mut self,
        field: u8,
        side: u8,
        values: &[f64],
        desc: ffi::MatrixDescriptor,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let (slot, name, _) = self.slot(field, side)?;
            *slot = Some(Bound::PerStation(matrix_from_bridge(name, values, desc)?));
            Ok(())
        })
    }

    /// Set a piecewise-constant bound in the path parameter.
    fn set_piecewise(
        &mut self,
        field: u8,
        side: u8,
        breaks: &[f64],
        values: &[f64],
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let (slot, _, _) = self.slot(field, side)?;
            *slot = Some(Bound::piecewise(breaks, values).map_err(copp_error_to_bridge_message)?);
            Ok(())
        })
    }

    /// Set a bound computed by a C++ function of the path parameter.
    fn set_function(
        &mut self,
        field: u8,
        side: u8,
        function: UniquePtr<ffi::CppBoundFunction>,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let (slot, name, side_name) = self.slot(field, side)?;
            if function.is_null() {
                return Err(format!("{name}: the {side_name} bound function is null"));
            }
            let bound = CppBound {
                inner: function,
                name,
                side: side_name,
            };
            *slot = Some(Bound::from_fn(move |s, out| bound.call(s, out)));
            Ok(())
        })
    }

    /// The signed bound of `field`, or `None` when neither side is set.
    fn take_signed(&mut self, field: usize) -> Result<Option<SignedBound>, String> {
        let [max, min] = std::mem::take(&mut self.bounds[field]);
        match (max, min) {
            (None, None) => Ok(None),
            (Some(max), Some(min)) => Ok(Some(SignedBound::new(max, min))),
            _ => Err(format!(
                "{}: set both `max` and `min`, or neither",
                LIMIT_FIELDS[field]
            )),
        }
    }

    fn into_kinematic(mut self: Box<Self>) -> Result<KinematicLimits, String> {
        let mut limits = KinematicLimits::new();
        limits.component_velocity = self.take_signed(0)?;
        limits.component_acceleration = self.take_signed(1)?;
        limits.component_jerk = self.take_signed(2)?;
        Ok(limits)
    }

    fn into_torque(mut self: Box<Self>) -> Result<TorqueLimits, String> {
        let mut limits = TorqueLimits::new();
        limits.torque = self.take_signed(3)?;
        Ok(limits)
    }
}

impl DerivativesResult {
    fn from_derivatives(derivatives: PathDerivatives) -> Result<Self, String> {
        let missing = |name: &str| format!("PathInstance::eval returned no `{name}`");
        let (rows, cols) = derivatives.q.shape();
        let dq = derivatives.dq.ok_or_else(|| missing("dq"))?;
        let ddq = derivatives.ddq.ok_or_else(|| missing("ddq"))?;
        Ok(Self {
            rows,
            cols,
            q: derivatives.q.data.into(),
            dq: dq.data.into(),
            ddq: ddq.data.into(),
            dddq: derivatives.dddq.map(|dddq| dddq.data.into()),
        })
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn q(&self) -> &[f64] {
        &self.q
    }

    fn dq(&self) -> &[f64] {
        &self.dq
    }

    fn ddq(&self) -> &[f64] {
        &self.ddq
    }

    fn has_dddq(&self) -> bool {
        self.dddq.is_some()
    }

    fn dddq(&self) -> &[f64] {
        self.dddq.as_deref().unwrap_or(&[])
    }
}

impl RowsHandle {
    fn new(constraints: Constraints) -> Self {
        Self {
            rows: BorrowCell::new("Constraints", constraints),
        }
    }

    fn read(&self) -> Result<ReadGuard<'_, Constraints>, String> {
        self.rows.read()
    }

    fn write(&self) -> Result<WriteGuard<'_, Constraints>, String> {
        self.rows.write()
    }

    /// Add the rows of `limits` on the stations of `instance`: new stations
    /// after the last one, or more rows on stations that exist.
    fn add_limits(
        &self,
        limits: &LimitSetHandle,
        instance: &InstanceHandle,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let instance = instance.get()?;
            let limits = limits.limits.read()?;
            let mut rows = self.write()?;
            with_callback_scope(|| rows.add_limits(&limits, instance).map(|_| ()))
        })
    }

    /// Append strictly increasing stations.
    fn append_s(&self, s: &[f64]) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?
                .with_s(s)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    }

    /// Clear all stations and rows.
    fn clear_constraints(&self, keep_idx_s: bool) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?.clear(keep_idx_s);
            Ok(())
        })
    }

    /// Pop stations from the front by count.
    fn pop_front_n(&self, n_cols: usize) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?
                .pop_front(ModePopConstraints::PopNCols(n_cols));
            Ok(())
        })
    }

    /// Pop stations from the back by count.
    fn pop_back_n(&self, n_cols: usize) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?
                .pop_back(ModePopConstraints::PopNCols(n_cols));
            Ok(())
        })
    }

    /// Pop front stations until the logical window starts at `idx_s_cut`.
    fn pop_front_until(&self, idx_s_cut: usize) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?
                .pop_front(ModePopConstraints::CutAtIdxS(idx_s_cut));
            Ok(())
        })
    }

    /// Pop back stations until the logical window ends at `idx_s_cut`.
    fn pop_back_until(&self, idx_s_cut: usize) -> Result<(), String> {
        catch_bridge_panic(|| {
            self.write()?
                .pop_back(ModePopConstraints::CutAtIdxS(idx_s_cut));
            Ok(())
        })
    }

    /// Add or tighten first-order constraints from a vector.
    fn add_constraint_1st_vector(&self, amax: &[f64], idx_s: usize) -> Result<(), String> {
        catch_bridge_panic(|| {
            let mut constraints = self.write()?;
            if amax.is_empty() {
                return Ok(());
            }
            constraints
                .with_constraint_1order(amax, idx_s)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    }

    /// Add or tighten first-order constraints from a matrix.
    fn add_constraint_1st_matrix(
        &self,
        amax_data: &[f64],
        amax_desc: ffi::MatrixDescriptor,
        idx_s: usize,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let mut constraints = self.write()?;
            let amax = matrix_from_bridge("amax", amax_data, amax_desc)?;
            if amax.ncols() == 0 || amax.nrows() == 0 {
                return Ok(());
            }
            constraints
                .with_constraint_1order(&amax.as_view(), idx_s)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    }

    /// Add second-order raw constraint rows.
    #[allow(clippy::too_many_arguments)]
    fn add_constraint_2nd(
        &self,
        acc_a_data: &[f64],
        acc_a_desc: ffi::MatrixDescriptor,
        acc_b_data: &[f64],
        acc_b_desc: ffi::MatrixDescriptor,
        acc_max_data: &[f64],
        acc_max_desc: ffi::MatrixDescriptor,
        idx_s: usize,
        is_negative: bool,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let mut constraints = self.write()?;
            let acc_a = matrix_from_bridge("acc_a", acc_a_data, acc_a_desc)?;
            let acc_b = matrix_from_bridge("acc_b", acc_b_data, acc_b_desc)?;
            let acc_max = matrix_from_bridge("acc_max", acc_max_data, acc_max_desc)?;
            if acc_a.shape() != acc_b.shape() || acc_a.shape() != acc_max.shape() {
                return Err("second-order constraints: matrix shapes do not match".into());
            }
            if acc_a.ncols() == 0 || acc_a.nrows() == 0 {
                return Ok(());
            }
            constraints
                .with_constraint_2order(
                    &acc_a.as_view(),
                    &acc_b.as_view(),
                    &acc_max.as_view(),
                    idx_s,
                    is_negative,
                )
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    }

    /// Add third-order raw constraint rows.
    #[allow(clippy::too_many_arguments)]
    fn add_constraint_3rd(
        &self,
        jerk_a_data: &[f64],
        jerk_a_desc: ffi::MatrixDescriptor,
        jerk_b_data: &[f64],
        jerk_b_desc: ffi::MatrixDescriptor,
        jerk_c_data: &[f64],
        jerk_c_desc: ffi::MatrixDescriptor,
        jerk_d_data: &[f64],
        jerk_d_desc: ffi::MatrixDescriptor,
        jerk_max_data: &[f64],
        jerk_max_desc: ffi::MatrixDescriptor,
        idx_s: usize,
        is_negative: bool,
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let mut constraints = self.write()?;
            let jerk_a = matrix_from_bridge("jerk_a", jerk_a_data, jerk_a_desc)?;
            let jerk_b = matrix_from_bridge("jerk_b", jerk_b_data, jerk_b_desc)?;
            let jerk_c = matrix_from_bridge("jerk_c", jerk_c_data, jerk_c_desc)?;
            let jerk_d = matrix_from_bridge("jerk_d", jerk_d_data, jerk_d_desc)?;
            let jerk_max = matrix_from_bridge("jerk_max", jerk_max_data, jerk_max_desc)?;
            let shape = jerk_a.shape();
            if [
                jerk_b.shape(),
                jerk_c.shape(),
                jerk_d.shape(),
                jerk_max.shape(),
            ]
            .iter()
            .any(|&other| other != shape)
            {
                return Err("third-order constraints: matrix shapes do not match".into());
            }
            if jerk_a.ncols() == 0 || jerk_a.nrows() == 0 {
                return Ok(());
            }
            constraints
                .with_constraint_3order(
                    &jerk_a.as_view(),
                    &jerk_b.as_view(),
                    &jerk_c.as_view(),
                    &jerk_d.as_view(),
                    &jerk_max.as_view(),
                    idx_s,
                    is_negative,
                )
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    }

    /// Return the number of stations.
    fn len(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.read()?.len())
        })
    }

    /// Return the allocated station capacity.
    fn capacity(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.read()?.capacity())
        })
    }

    /// Return whether there are no stations.
    fn is_empty(&self) -> Result<bool, String> {
        catch_bridge_panic(|| {
            Ok(self.read()?.is_empty())
        })
    }

    /// Return the first global station id.
    fn idx_s_start(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.read()?.idx_s_start())
        })
    }

    /// Return the global station id one past the last station.
    fn idx_s_end(&self) -> Result<usize, String> {
        catch_bridge_panic(|| {
            Ok(self.read()?.idx_s_end())
        })
    }

    /// Export station values over `[idx_s_from, idx_s_to)`.
    fn s_values(&self, idx_s_from: usize, idx_s_to: usize) -> Result<Box<VecF64Result>, String> {
        catch_bridge_panic(|| {
            let rows = self.read()?;
            let values = rows
                .s_vec(idx_s_from, idx_s_to)
                .map_err(|error| error.to_string())?;
            Ok(Box::new(VecF64Result { values }))
        })
    }

    /// Export first-order upper bounds over `[idx_s_from, idx_s_to)`.
    fn amax_values(&self, idx_s_from: usize, idx_s_to: usize) -> Result<Box<VecF64Result>, String> {
        catch_bridge_panic(|| {
            let rows = self.read()?;
            let values = rows
                .amax_vec(idx_s_from, idx_s_to)
                .map_err(|error| error.to_string())?;
            Ok(Box::new(VecF64Result { values }))
        })
    }

    /// Read one station value by global station id.
    fn s_value(&self, idx_s: usize) -> Result<f64, String> {
        catch_bridge_panic(|| {
            self.read()?
                .get_s(idx_s)
                .map_err(|error| error.to_string())
        })
    }

    /// Read one first-order upper bound by global station id.
    fn amax_value(&self, idx_s: usize) -> Result<f64, String> {
        catch_bridge_panic(|| {
            self.read()?
                .get_amax(idx_s)
                .map_err(|error| error.to_string())
        })
    }

    /// Evaluate maximum TOPP2 violation magnitudes for node profile `a`.
    fn exceed_topp2(&self, idx_s_start: usize, a: &[f64]) -> Result<ffi::ExceedTopp2Bridge, String> {
        catch_bridge_panic(|| {
            let rows = self.read()?;
            let (exceed_1order, exceed_2order) = rows.exceed_topp2(idx_s_start, a);
            Ok(ffi::ExceedTopp2Bridge {
                exceed_1order,
                exceed_2order,
            })
        })
    }

    /// Evaluate maximum TOPP3 violation magnitudes for node profile `(a, b)`.
    fn exceed_topp3(
        &self,
        idx_s_start: usize,
        a: &[f64],
        b: &[f64],
        num_stationary_start: usize,
        num_stationary_end: usize,
    ) -> Result<ffi::ExceedTopp3Bridge, String> {
        catch_bridge_panic(|| {
            let rows = self.read()?;
            let (exceed_1order, exceed_2order, exceed_3order) = rows.exceed_topp3(
                idx_s_start,
                a,
                b,
                (num_stationary_start, num_stationary_end),
            );
            Ok(ffi::ExceedTopp3Bridge {
                exceed_1order,
                exceed_2order,
                exceed_3order,
            })
        })
    }
}

impl ffi::ProblemInputBridge<'_> {
    /// The rows as solver input, with the path instance behind them when the
    /// C++ input has one.
    fn input<'a>(&'a self, rows: &'a Constraints) -> ProblemInput<'a> {
        match &self.instance.instance {
            Some(instance) => ProblemInput::from((instance, rows)),
            None => ProblemInput::from(rows),
        }
    }

    /// A COPP2 problem builder over the rows, with the torque coefficients of
    /// the C++ input when it has some; `None` keeps the path regularity
    /// tolerance of the path instance.
    fn copp2_builder<'a>(
        &'a self,
        rows: &'a Constraints,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
        objectives: &'a [CoppObjective<'a>],
        path_regularity_tol: Option<f64>,
    ) -> crate::solver::copp2_socp::Copp2ProblemBuilder<'a> {
        let mut builder = crate::solver::copp2_socp::Copp2ProblemBuilder::new(
            self.input(rows),
            idx_s_interval,
            a_boundary,
            objectives,
        );
        if let Some(coefficients) = &self.torque.coefficients {
            builder = builder.with_torque_coefficients(coefficients);
        }
        if let Some(tol) = path_regularity_tol {
            builder = builder.with_path_regularity_tol(tol);
        }
        builder
    }

    /// Build a validated Rust TOPP2 problem over these rows; `None` keeps
    /// the path regularity tolerance of the path instance.
    fn with_topp2_problem<R>(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        path_regularity_tol: Option<f64>,
        f: impl FnOnce(&crate::solver::topp2_ra::Topp2Problem<'_>) -> Result<R, crate::diag::CoppError>,
    ) -> Result<R, String> {
        let rows = self.rows.read()?;
        let mut builder = crate::solver::topp2_ra::Topp2ProblemBuilder::new(
            self.input(&rows),
            (idx_s_start, idx_s_final),
            (a_start, a_final),
        );
        if let Some(tol) = path_regularity_tol {
            builder = builder.with_path_regularity_tol(tol);
        }
        let problem = builder.build().map_err(copp_error_to_bridge_message)?;
        f(&problem).map_err(copp_error_to_bridge_message)
    }

    /// Validate a TOPP2 problem descriptor and return its closed interval length.
    fn topp2_problem_s_len(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
    ) -> Result<usize, String> {
        catch_bridge_panic(|| {
            let tol = has_path_regularity_tol.then_some(path_regularity_tol);
            self.with_topp2_problem(idx_s_start, idx_s_final, a_start, a_final, tol, |problem| {
                Ok(problem.s_len())
            })
        })
    }

    /// Validate a COPP2 problem descriptor and return its closed interval length.
    #[allow(clippy::too_many_arguments)]
    fn copp2_problem_s_len(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
    ) -> Result<usize, String> {
        catch_bridge_panic(|| {
            let rows = self.rows.read()?;
            let objectives = objectives_from_bridge(objectives, objective_data)?;
            let problem = self
                .copp2_builder(
                    &rows,
                    (idx_s_start, idx_s_final),
                    (a_start, a_final),
                    &objectives,
                    has_path_regularity_tol.then_some(path_regularity_tol),
                )
                .build()
                .map_err(copp_error_to_bridge_message)?;
            Ok(problem.s_len())
        })
    }

    /// Compute backward-only TOPP2 reachable intervals.
    #[allow(clippy::too_many_arguments)]
    fn reach_set2_backward(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        lp_feas_tol: f64,
        a_cmp_abs_tol: f64,
        a_cmp_rel_tol: f64,
        verbosity: u8,
    ) -> Result<Box<ReachSet2Result>, String> {
        catch_bridge_panic(|| {
            let options = reach_set2_options_from_bridge(
                lp_feas_tol,
                a_cmp_abs_tol,
                a_cmp_rel_tol,
                verbosity,
            )?;
            let tol = has_path_regularity_tol.then_some(path_regularity_tol);
            self.with_topp2_problem(idx_s_start, idx_s_final, a_start, a_final, tol, |problem| {
                crate::solver::reach_set2::reach_set2_backward(problem, &options)
            })
            .map(|reach| {
                Box::new(ReachSet2Result {
                    a_max: reach.a_max,
                    a_min: reach.a_min,
                })
            })
        })
    }

    /// Compute bidirectional TOPP2 reachable intervals.
    #[allow(clippy::too_many_arguments)]
    fn reach_set2_bidirectional(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        lp_feas_tol: f64,
        a_cmp_abs_tol: f64,
        a_cmp_rel_tol: f64,
        verbosity: u8,
    ) -> Result<Box<ReachSet2Result>, String> {
        catch_bridge_panic(|| {
            let options = reach_set2_options_from_bridge(
                lp_feas_tol,
                a_cmp_abs_tol,
                a_cmp_rel_tol,
                verbosity,
            )?;
            let tol = has_path_regularity_tol.then_some(path_regularity_tol);
            self.with_topp2_problem(idx_s_start, idx_s_final, a_start, a_final, tol, |problem| {
                crate::solver::reach_set2::reach_set2_bidirectional(problem, &options)
            })
            .map(|reach| {
                Box::new(ReachSet2Result {
                    a_max: reach.a_max,
                    a_min: reach.a_min,
                })
            })
        })
    }

    /// Solve TOPP2-RA and return the node profile `a(s)`.
    #[allow(clippy::too_many_arguments)]
    fn topp2_ra_solve(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        lp_feas_tol: f64,
        a_cmp_abs_tol: f64,
        a_cmp_rel_tol: f64,
        verbosity: u8,
    ) -> Result<Box<VecF64Result>, String> {
        catch_bridge_panic(|| {
            let options = reach_set2_options_from_bridge(
                lp_feas_tol,
                a_cmp_abs_tol,
                a_cmp_rel_tol,
                verbosity,
            )?;
            let tol = has_path_regularity_tol.then_some(path_regularity_tol);
            let values = self.with_topp2_problem(
                idx_s_start,
                idx_s_final,
                a_start,
                a_final,
                tol,
                |problem| crate::solver::topp2_ra::topp2_ra(problem, &options),
            )?;
            Ok(Box::new(VecF64Result { values }))
        })
    }

    /// Solve COPP2-SOCP and return only the accepted `a(s)` profile.
    #[allow(clippy::too_many_arguments)]
    fn copp2_socp_solve(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<VecF64Result>, String> {
        catch_bridge_panic(|| {
            let rows = self.rows.read()?;
            let objectives = objectives_from_bridge(objectives, objective_data)?;
            let options = clarabel_options_from_bridge(options)?;
            let problem = self
                .copp2_builder(
                    &rows,
                    (idx_s_start, idx_s_final),
                    (a_start, a_final),
                    &objectives,
                    has_path_regularity_tol.then_some(path_regularity_tol),
                )
                .build()
                .map_err(copp_error_to_bridge_message)?;
            let values = crate::solver::copp2_socp::copp2_socp(&problem, &options)
                .map_err(copp_error_to_bridge_message)?;
            Ok(Box::new(VecF64Result { values }))
        })
    }

    /// Solve COPP2-SOCP and return full Clarabel diagnostics.
    #[allow(clippy::too_many_arguments)]
    fn copp2_socp_solve_expert(
        &self,
        idx_s_start: usize,
        idx_s_final: usize,
        a_start: f64,
        a_final: f64,
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Copp2SocpResult>, String> {
        catch_bridge_panic(|| {
            let rows = self.rows.read()?;
            let objectives = objectives_from_bridge(objectives, objective_data)?;
            let options = clarabel_options_from_bridge(options)?;
            let problem = self
                .copp2_builder(
                    &rows,
                    (idx_s_start, idx_s_final),
                    (a_start, a_final),
                    &objectives,
                    has_path_regularity_tol.then_some(path_regularity_tol),
                )
                .build()
                .map_err(copp_error_to_bridge_message)?;
            let expert = crate::solver::copp2_socp::copp2_socp_expert_with_info(&problem, &options)
                .map_err(copp_error_to_bridge_message)?;
            let objective_breakdown = expert
                .result
                .as_ref()
                .map(|a| {
                    objective_value_copp2_opt(&problem, problem.idx_s_interval.0, &objectives, a)
                })
                .transpose()
                .map_err(copp_error_to_bridge_message)?;
            Ok(Box::new(copp2_result_from_solution(
                expert.result,
                expert.solution,
                expert.linsolver,
                objective_breakdown,
            )))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn with_topp3_problem<R>(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        path_regularity_tol: Option<f64>,
        f: impl FnOnce(
            &crate::copp::copp3::stable::basic::Topp3Problem<'_>,
        ) -> Result<R, crate::diag::CoppError>,
    ) -> Result<R, String> {
        let rows = self.rows.read()?;
        let linearization_mode = linearization_mode_from_bridge(b_linearization);
        let mut builder = crate::solver::topp3_lp::Topp3ProblemBuilder::new(
            self.input(&rows),
            idx_s_start,
            a_linearization,
            (a_start, a_final),
            (b_start, b_final),
        )
        .with_num_stationary_max_pair((num_stationary_max_start, num_stationary_max_end))
        .with_a_linearization_floor(a_linearization_floor)
        .with_linearization_mode(linearization_mode);
        if !amax_substitute.is_empty() {
            builder = builder.with_amax_substitute(amax_substitute);
        }
        if let Some(tol) = path_regularity_tol {
            builder = builder.with_path_regularity_tol(tol);
        }
        let problem = builder
            .build_with_linearization()
            .map_err(copp_error_to_bridge_message)?;
        f(&problem).map_err(copp_error_to_bridge_message)
    }

    /// Validate and immediately linearize a TOPP3 problem descriptor.
    #[allow(clippy::too_many_arguments)]
    fn topp3_problem_prepare(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
    ) -> Result<ffi::Topp3ProblemInfoBridge, String> {
        catch_bridge_panic(|| {
            self.with_topp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                |problem| {
                    topp3_problem_info_from_parts(
                        problem.idx_s_start,
                        problem.a_linearization.len(),
                        problem.num_stationary,
                    )
                    .map_err(|error| {
                        crate::diag::CoppError::InvalidInput("topp3_problem".into(), error)
                    })
                },
            )
        })
    }

    /// Solve TOPP3-LP and return only the accepted profile.
    #[allow(clippy::too_many_arguments)]
    fn topp3_lp_solve(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Profile3rdResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_topp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                |problem| crate::solver::topp3_lp::topp3_lp(problem, &options),
            )
            .map(|profile| Box::new(Profile3rdResult::from(profile)))
        })
    }

    /// Solve TOPP3-LP and return full Clarabel diagnostics.
    #[allow(clippy::too_many_arguments)]
    fn topp3_lp_solve_expert(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Topp3SolverResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_topp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                |problem| crate::solver::topp3_lp::topp3_lp_expert_with_info(problem, &options),
            )
            .map(|expert| {
                Box::new(topp3_result_from_solution(
                    expert.result,
                    expert.solution,
                    expert.linsolver,
                    None,
                ))
            })
        })
    }

    /// Solve TOPP3-SOCP and return only the accepted profile.
    #[allow(clippy::too_many_arguments)]
    fn topp3_socp_solve(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Profile3rdResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_topp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                |problem| crate::solver::topp3_socp::topp3_socp(problem, &options),
            )
            .map(|profile| Box::new(Profile3rdResult::from(profile)))
        })
    }

    /// Solve TOPP3-SOCP and return full Clarabel diagnostics.
    #[allow(clippy::too_many_arguments)]
    fn topp3_socp_solve_expert(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Topp3SolverResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_topp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                |problem| crate::solver::topp3_socp::topp3_socp_expert_with_info(problem, &options),
            )
            .map(|expert| {
                Box::new(topp3_result_from_solution(
                    expert.result,
                    expert.solution,
                    expert.linsolver,
                    None,
                ))
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn with_copp3_problem<R>(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        path_regularity_tol: Option<f64>,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        f: impl FnOnce(
            &crate::copp::copp3::stable::basic::Copp3Problem<'_>,
            &[CoppObjective<'_>],
        ) -> Result<R, crate::diag::CoppError>,
    ) -> Result<R, String> {
        let rows = self.rows.read()?;
        let objectives = objectives_from_bridge(objectives, objective_data)?;
        let linearization_mode = linearization_mode_from_bridge(b_linearization);
        let mut builder = crate::solver::copp3_socp::Copp3ProblemBuilder::new(
            self.input(&rows),
            &objectives,
            idx_s_start,
            a_linearization,
            (a_start, a_final),
            (b_start, b_final),
        )
        .with_num_stationary_max_pair((num_stationary_max_start, num_stationary_max_end))
        .with_a_linearization_floor(a_linearization_floor)
        .with_linearization_mode(linearization_mode);
        if !amax_substitute.is_empty() {
            builder = builder.with_amax_substitute(amax_substitute);
        }
        if let Some(tol) = path_regularity_tol {
            builder = builder.with_path_regularity_tol(tol);
        }
        if let Some(coefficients) = &self.torque.coefficients {
            builder = builder.with_torque_coefficients(coefficients);
        }
        let problem = builder
            .build_with_linearization()
            .map_err(copp_error_to_bridge_message)?;
        f(&problem, &objectives).map_err(copp_error_to_bridge_message)
    }

    /// Validate and immediately linearize a COPP3 problem descriptor.
    #[allow(clippy::too_many_arguments)]
    fn copp3_problem_prepare(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
    ) -> Result<ffi::Topp3ProblemInfoBridge, String> {
        catch_bridge_panic(|| {
            self.with_copp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                objectives,
                objective_data,
                |problem, _| {
                    topp3_problem_info_from_parts(
                        problem.idx_s_start,
                        problem.a_linearization.len(),
                        problem.num_stationary,
                    )
                    .map_err(|error| {
                        crate::diag::CoppError::InvalidInput("copp3_problem".into(), error)
                    })
                },
            )
        })
    }

    /// Solve COPP3-SOCP and return only the accepted profile.
    #[allow(clippy::too_many_arguments)]
    fn copp3_socp_solve(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Profile3rdResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_copp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                objectives,
                objective_data,
                |problem, _| crate::solver::copp3_socp::copp3_socp(problem, &options),
            )
            .map(|profile| Box::new(Profile3rdResult::from(profile)))
        })
    }

    /// Solve COPP3-SOCP and return full Clarabel diagnostics.
    #[allow(clippy::too_many_arguments)]
    fn copp3_socp_solve_expert(
        &self,
        idx_s_start: usize,
        a_linearization: &[f64],
        b_linearization: &[f64],
        a_start: f64,
        a_final: f64,
        b_start: f64,
        b_final: f64,
        num_stationary_max_start: usize,
        num_stationary_max_end: usize,
        a_linearization_floor: f64,
        amax_substitute: &[f64],
        has_path_regularity_tol: bool,
        path_regularity_tol: f64,
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        options: ffi::ClarabelOptionsBridge,
    ) -> Result<Box<Topp3SolverResult>, String> {
        catch_bridge_panic(|| {
            let options = clarabel_options_from_bridge(options)?;
            self.with_copp3_problem(
                idx_s_start,
                a_linearization,
                b_linearization,
                a_start,
                a_final,
                b_start,
                b_final,
                num_stationary_max_start,
                num_stationary_max_end,
                a_linearization_floor,
                amax_substitute,
                has_path_regularity_tol.then_some(path_regularity_tol),
                objectives,
                objective_data,
                |problem, _| {
                    let expert =
                        crate::solver::copp3_socp::copp3_socp_expert_with_info(problem, &options)?;
                    let objective_breakdown = expert
                        .result
                        .as_ref()
                        .map(|profile| objective_value_copp3_opt(problem, profile.as_parts()))
                        .transpose()?;
                    Ok(topp3_result_from_solution(
                        expert.result,
                        expert.solution,
                        expert.linsolver,
                        objective_breakdown,
                    ))
                },
            )
            .map(Box::new)
        })
    }
}

/// The result of a third-order SCP run, as C++
/// `copp::solver::topp3::ScpResult` receives it.
pub struct ScpRunResult {
    profile: Profile3rdResult,
    iterations: usize,
    stop_reason: u8,
}

impl From<crate::solver::topp3_lp::ScpResult> for ScpRunResult {
    fn from(result: crate::solver::topp3_lp::ScpResult) -> Self {
        let stop_reason = match result.stop_reason {
            crate::solver::topp3_lp::ScpStopReason::IterationLimit => 0,
            crate::solver::topp3_lp::ScpStopReason::ObjectiveTolerance => 1,
        };
        Self {
            profile: Profile3rdResult::from(result.profile),
            iterations: result.iterations,
            stop_reason,
        }
    }
}

impl ScpRunResult {
    /// The profile of the last third-order solve of the run.
    fn profile(&self) -> &Profile3rdResult {
        &self.profile
    }

    /// The number of third-order solves of the run.
    fn iterations(&self) -> usize {
        self.iterations
    }

    /// Why the run stopped: `0` iteration limit, `1` objective tolerance.
    fn stop_reason(&self) -> u8 {
        self.stop_reason
    }
}

/// The settings of an SCP run.
fn scp_options_from_bridge(
    options: ffi::ScpOptionsBridge,
) -> Result<crate::solver::topp3_lp::ScpOptions, String> {
    crate::solver::topp3_lp::ScpOptionsBuilder::new()
        .max_iterations(options.max_iterations)
        .objective_rel_tol(
            options
                .has_objective_rel_tol
                .then_some(options.objective_rel_tol),
        )
        .consecutive_hits(options.consecutive_hits)
        .amax_substitute(options.amax_substitute)
        .build()
        .map_err(copp_error_to_bridge_message)
}

impl VecF64Result {
    /// Borrow the owned vector result as a slice for immediate C++ copying.
    fn values(&self) -> &[f64] {
        &self.values
    }
}

impl From<crate::copp::copp3::Topp3Profile> for Profile3rdResult {
    fn from(profile: crate::copp::copp3::Topp3Profile) -> Self {
        let (a, b, num_stationary) = profile.into_parts();
        Self {
            a,
            b,
            num_stationary,
        }
    }
}

impl Profile3rdResult {
    /// Borrow node profile `a(s) = dot{s}^2` for immediate C++ copying.
    fn a(&self) -> &[f64] {
        &self.a
    }

    /// Borrow node profile `b(s) = ddot{s}` for immediate C++ copying.
    fn b(&self) -> &[f64] {
        &self.b
    }

    /// Number of stationary intervals at the beginning of the profile.
    fn num_stationary_start(&self) -> usize {
        self.num_stationary.0
    }

    /// Number of stationary intervals at the end of the profile.
    fn num_stationary_end(&self) -> usize {
        self.num_stationary.1
    }
}

impl ReachSet2Result {
    /// Borrow upper reachable bounds for immediate C++ copying.
    fn a_max(&self) -> &[f64] {
        &self.a_max
    }

    /// Borrow lower reachable bounds for immediate C++ copying.
    fn a_min(&self) -> &[f64] {
        &self.a_min
    }
}

impl Copp2SocpResult {
    fn has_a(&self) -> bool {
        self.a.is_some()
    }

    fn a(&self) -> &[f64] {
        self.a.as_deref().unwrap_or(&[])
    }

    fn x(&self) -> &[f64] {
        &self.x
    }

    fn z(&self) -> &[f64] {
        &self.z
    }

    fn s(&self) -> &[f64] {
        &self.s
    }

    fn solver_status(&self) -> u8 {
        self.solver_status
    }

    fn obj_val(&self) -> f64 {
        self.obj_val
    }

    fn obj_val_dual(&self) -> f64 {
        self.obj_val_dual
    }

    fn solve_time(&self) -> f64 {
        self.solve_time
    }

    fn iterations(&self) -> u32 {
        self.iterations
    }

    fn r_prim(&self) -> f64 {
        self.r_prim
    }

    fn r_dual(&self) -> f64 {
        self.r_dual
    }

    fn linsolver(&self) -> ffi::LinearSolverInfoBridge {
        ffi::LinearSolverInfoBridge {
            method: self.linsolver.method,
            threads: self.linsolver.threads,
            direct: self.linsolver.direct,
            nnz_a: self.linsolver.nnz_a,
            nnz_l: self.linsolver.nnz_l,
        }
    }

    fn has_objective_value(&self) -> bool {
        self.objective_value.is_some()
    }

    fn objective_value(&self) -> f64 {
        self.objective_value.unwrap_or(f64::NAN)
    }

    fn objective_terms(&self) -> &[f64] {
        &self.objective_terms
    }
}

impl Topp3SolverResult {
    fn has_profile(&self) -> bool {
        self.profile.is_some()
    }

    fn profile_a(&self) -> &[f64] {
        self.profile
            .as_ref()
            .map(|profile| profile.a.as_slice())
            .unwrap_or(&[])
    }

    fn profile_b(&self) -> &[f64] {
        self.profile
            .as_ref()
            .map(|profile| profile.b.as_slice())
            .unwrap_or(&[])
    }

    fn profile_num_stationary_start(&self) -> usize {
        self.profile
            .as_ref()
            .map(|profile| profile.num_stationary.0)
            .unwrap_or(0)
    }

    fn profile_num_stationary_end(&self) -> usize {
        self.profile
            .as_ref()
            .map(|profile| profile.num_stationary.1)
            .unwrap_or(0)
    }

    fn x(&self) -> &[f64] {
        &self.x
    }

    fn z(&self) -> &[f64] {
        &self.z
    }

    fn s(&self) -> &[f64] {
        &self.s
    }

    fn solver_status(&self) -> u8 {
        self.solver_status
    }

    fn obj_val(&self) -> f64 {
        self.obj_val
    }

    fn obj_val_dual(&self) -> f64 {
        self.obj_val_dual
    }

    fn solve_time(&self) -> f64 {
        self.solve_time
    }

    fn iterations(&self) -> u32 {
        self.iterations
    }

    fn r_prim(&self) -> f64 {
        self.r_prim
    }

    fn r_dual(&self) -> f64 {
        self.r_dual
    }

    fn linsolver(&self) -> ffi::LinearSolverInfoBridge {
        ffi::LinearSolverInfoBridge {
            method: self.linsolver.method,
            threads: self.linsolver.threads,
            direct: self.linsolver.direct,
            nnz_a: self.linsolver.nnz_a,
            nnz_l: self.linsolver.nnz_l,
        }
    }

    fn has_objective_value(&self) -> bool {
        self.objective_value.is_some()
    }

    fn objective_value(&self) -> f64 {
        self.objective_value.unwrap_or(f64::NAN)
    }

    fn objective_terms(&self) -> &[f64] {
        &self.objective_terms
    }
}

impl PathEvalQResult {
    fn q(&self) -> &[f64] {
        &self.q
    }
}

impl PathEval2Result {
    fn q(&self) -> &[f64] {
        &self.q
    }

    fn dq(&self) -> &[f64] {
        &self.dq
    }

    fn ddq(&self) -> &[f64] {
        &self.ddq
    }
}

impl PathEval3Result {
    fn q(&self) -> &[f64] {
        &self.q
    }

    fn dq(&self) -> &[f64] {
        &self.dq
    }

    fn ddq(&self) -> &[f64] {
        &self.ddq
    }

    fn dddq(&self) -> &[f64] {
        &self.dddq
    }
}

impl SmoothingReportResult {
    fn has_report(&self) -> bool {
        self.report.is_some()
    }

    fn axes(&self) -> &[usize] {
        self.report
            .as_ref()
            .map(|report| report.axes.as_slice())
            .unwrap_or(&[])
    }

    fn segments(&self) -> usize {
        self.report.as_ref().map_or(0, |report| report.segments)
    }

    fn interpolated_segments(&self) -> usize {
        self.report
            .as_ref()
            .map_or(0, |report| report.interpolated_segments)
    }

    fn refinements(&self) -> usize {
        self.report.as_ref().map_or(0, |report| report.refinements)
    }

    fn fitting_rows(&self) -> usize {
        self.report.as_ref().map_or(0, |report| report.fitting_rows)
    }

    fn checked_intervals(&self) -> usize {
        self.report
            .as_ref()
            .map_or(0, |report| report.checked_intervals)
    }

    fn max_errors(&self) -> &[f64] {
        self.report
            .as_ref()
            .map(|report| report.max_errors.as_slice())
            .unwrap_or(&[])
    }
}

impl TimeProfile2Result {
    fn ok(&self) -> bool {
        self.ok
    }

    fn message(&self) -> String {
        self.message.clone()
    }

    fn t_final(&self) -> f64 {
        self.t_final
    }

    fn t_s(&self) -> &[f64] {
        &self.t_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bridge limits with the constant bounds `[-value, value]` on each listed
    /// field, by bridge id.
    fn symmetric_limits(fields: &[(u8, f64)]) -> Box<LimitsBridge> {
        let mut limits = limits_new();
        for &(field, value) in fields {
            limits.set_constant(field, 0, value).unwrap();
            limits.set_constant(field, 1, -value).unwrap();
        }
        limits
    }

    /// The error of a bridge call that must fail.
    fn expect_err<T>(result: Result<T, String>) -> String {
        match result {
            Ok(_) => panic!("expected the bridge call to fail"),
            Err(error) => error,
        }
    }

    /// A two-axis quintic spline path through three waypoints on `[0, 1]`.
    fn waypoint_path() -> Box<PathHandle> {
        let waypoints = [
            0.0, 0.0, //
            0.5, 0.25, //
            1.0, 1.0,
        ];
        path_from_waypoints(
            &waypoints,
            2,
            3,
            2,
            5,
            0.0,
            1.0,
            0,
            0,
            &[],
            0,
            0,
            0,
            &[],
            0,
            0,
            0,
        )
        .unwrap()
    }

    /// The empty handles of a solver input without a path instance or without
    /// torque coefficients.
    static NO_INSTANCE: InstanceHandle = InstanceHandle { instance: None };
    static NO_TORQUE: TorqueHandle = TorqueHandle { coefficients: None };

    impl RowsHandle {
        /// These rows alone as solver input.
        fn input(&self) -> ffi::ProblemInputBridge<'_> {
            ffi::ProblemInputBridge {
                rows: self,
                instance: &NO_INSTANCE,
                torque: &NO_TORQUE,
            }
        }
    }

    /// `rows` as solver input, together with the path instance behind them.
    fn paired<'a>(
        instance: &'a InstanceHandle,
        rows: &'a RowsHandle,
    ) -> ffi::ProblemInputBridge<'a> {
        ffi::ProblemInputBridge {
            rows,
            instance,
            torque: &NO_TORQUE,
        }
    }

    /// A path instance and the constraint rows of its limits.
    struct Tracked {
        instance: Box<InstanceHandle>,
        rows: Box<RowsHandle>,
    }

    impl Tracked {
        /// The rows of `limits` on the stations of `instance`.
        fn new(instance: Box<InstanceHandle>, limits: &LimitSetHandle) -> Self {
            let rows = instance.generate_constraints(limits).unwrap();
            Self { instance, rows }
        }

        /// The instance and its rows as solver input.
        fn input(&self) -> ffi::ProblemInputBridge<'_> {
            paired(&self.instance, &self.rows)
        }
    }

    /// A limit set of `robot` with the constant bounds `[-value, value]` on
    /// each listed kinematic field of the configuration space.
    fn kinematic_limit_set(robot: &RobotHandle, fields: &[(u8, f64)]) -> Box<LimitSetHandle> {
        let limits = limit_set_new(robot);
        limits
            .add_kinematic(robot.config(), symmetric_limits(fields))
            .unwrap();
        limits
    }

    /// Test purpose: verify the Rust bridge exposes the crate version used by
    /// the public C++ `copp::version()` facade.
    #[test]
    fn version_smoke() {
        assert!(!version().is_empty());
    }

    /// Test purpose: exercise TOPP2 interpolation bridge functions and result
    /// accessors without going through the public C++ wrapper.
    #[test]
    fn s_to_t_topp2_smoke() {
        let s = [0.0, 0.5, 1.0];
        let a = [1.0, 1.0, 1.0];

        let b = a_to_b_topp2(&s, &a).unwrap();
        let result = s_to_t_topp2(&s, &a, 0.0);
        let s_t_uniform = t_to_s_topp2_uniform(&s, &a, result.t_s(), 0.0, 0.25, true).unwrap();
        let t_sample = [0.0, 0.25, 0.5, 0.75, 1.0];
        let s_t_samples = t_to_s_topp2_samples(&s, &a, result.t_s(), &t_sample).unwrap();

        assert_eq!(b.values(), &[0.0, 0.0]);
        assert!(result.ok());
        assert_eq!(result.message(), "");
        assert!((result.t_final() - 1.0).abs() < 1.0e-12);
        assert_eq!(result.t_s(), &[0.0, 0.5, 1.0]);
        assert_eq!(s_t_uniform.values(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(s_t_samples.values(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    /// Test purpose: exercise TOPP3 interpolation bridge functions, including
    /// node-based `a/b` arrays and stationary-count arguments.
    #[test]
    fn s_to_t_topp3_smoke() {
        let s = [0.0, 0.5, 1.0];
        let a = [1.0, 1.0, 1.0];
        let b = [0.0, 0.0, 0.0];

        let result = s_to_t_topp3(&s, &a, &b, 0, 0, 0.0);
        let s_t_uniform =
            t_to_s_topp3_uniform(&s, &a, &b, 0, 0, result.t_s(), 0.0, 0.25, true).unwrap();
        let t_sample = [0.0, 0.25, 0.5, 0.75, 1.0];
        let s_t_samples = t_to_s_topp3_samples(&s, &a, &b, 0, 0, result.t_s(), &t_sample).unwrap();

        assert!(result.ok());
        assert_eq!(result.message(), "");
        assert!((result.t_final() - 1.0).abs() < 1.0e-12);
        assert_eq!(result.t_s(), &[0.0, 0.5, 1.0]);
        assert_eq!(s_t_uniform.values(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(s_t_samples.values(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    /// Test purpose: run TOPP3-LP, TOPP3-SOCP, and COPP3-SOCP through the raw
    /// bridge to ensure profile/expert result copying stays compatible with Rust.
    #[test]
    fn topp3_solvers_smoke() {
        let s = [0.0, 0.25, 0.5, 0.75, 1.0];
        let amax = [1.0; 5];
        let a_linearization = [0.25; 5];
        let make_options = || {
            let mut options = clarabel_default_options();
            options.allow_almost_solved = true;
            options
        };
        let objectives = [ffi::ObjectiveDescriptor {
            kind: 0,
            weight: 1.0,
            first_offset: 0,
            first_len: 0,
            second_offset: 0,
            second_len: 0,
        }];

        let robot = constraints_new(5).unwrap();
        robot.append_s(&s).unwrap();
        robot.add_constraint_1st_vector(&amax, 0).unwrap();

        let info = robot
            .input()
            .topp3_problem_prepare(
                0,
                &a_linearization,
                &[],
                0.25,
                0.25,
                0.0,
                0.0,
                1,
                1,
                1.0e-10,
                &[],
                false,
                0.0,
            )
            .unwrap();
        assert_eq!(info.s_len, 5);
        assert_eq!(info.idx_s_final, 4);
        assert_eq!(info.num_stationary_start, 0);
        assert_eq!(info.num_stationary_end, 0);
        let lp = robot
            .input()
            .topp3_lp_solve(
                0,
                &a_linearization,
                &[],
                0.25,
                0.25,
                0.0,
                0.0,
                1,
                1,
                1.0e-10,
                &[],
                false,
                0.0,
                make_options(),
            )
            .unwrap();
        assert_eq!(lp.a().len(), 5);
        assert_eq!(lp.b().len(), 5);
        let socp = robot
            .input()
            .topp3_socp_solve(
                0,
                &a_linearization,
                &[],
                0.25,
                0.25,
                0.0,
                0.0,
                1,
                1,
                1.0e-10,
                &[],
                false,
                0.0,
                make_options(),
            )
            .unwrap();
        assert_eq!(socp.a().len(), 5);
        assert_eq!(socp.b().len(), 5);

        let copp_info = robot
            .input()
            .copp3_problem_prepare(
                0,
                &a_linearization,
                &[],
                0.25,
                0.25,
                0.0,
                0.0,
                1,
                1,
                1.0e-10,
                &[],
                false,
                0.0,
                &objectives,
                &[],
            )
            .unwrap();
        assert_eq!(copp_info.s_len, 5);
        let expert = robot
            .input()
            .copp3_socp_solve_expert(
                0,
                &a_linearization,
                &[],
                0.25,
                0.25,
                0.0,
                0.0,
                1,
                1,
                1.0e-10,
                &[],
                false,
                0.0,
                &objectives,
                &[],
                make_options(),
            )
            .unwrap();
        assert!(expert.has_profile());
        assert_eq!(expert.profile_a().len(), 5);
        assert_eq!(expert.profile_b().len(), 5);
        assert!(expert.has_objective_value());
        assert_eq!(expert.objective_terms().len(), 1);
    }

    /// Test purpose: split a polyline into straight legs and build one line;
    /// wrong input reports an error.
    #[test]
    fn straight_paths_bridge_smoke() {
        let corner = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let desc = ffi::MatrixDescriptor {
            rows: 2,
            cols: 3,
            leading_dim: 2,
            layout: 0,
        };
        let legs = path_from_polyline_legs(&corner, desc).unwrap();
        assert_eq!(legs.len(), 2);
        assert!(legs.get(2).is_err());
        let second = legs.get(1).unwrap();
        assert_eq!((second.s_min(), second.s_max()), (1.0, 2.0));
        let line = path_from_line_segment(&[0.0, 0.0], &[1.0, 0.0], 0.0, 1.0, 0).unwrap();
        assert_eq!(line.dim(), 2);
        assert!(path_from_line_segment(&[0.0], &[0.0], 0.0, 1.0, 0).is_err());
    }

    /// Test purpose: build a Rust path from bridged waypoint data and verify
    /// second-/third-order evaluation result accessors.
    #[test]
    fn path_from_waypoints_smoke() {
        let waypoints = [
            0.0, 0.0, //
            0.5, 0.25, //
            1.0, 1.0,
        ];
        let path = path_from_waypoints(
            &waypoints,
            2,
            3,
            2,
            5,
            0.0,
            1.0,
            0,
            0,
            &[],
            0,
            0,
            0,
            &[],
            0,
            0,
            0,
        )
        .unwrap();
        assert!(path_from_waypoints(
            &waypoints, 2, 3, 2, 5, 0.0, 1.0, 0, 99, &[], 0, 0, 0, &[], 0, 0, 0,
        )
        .is_err());
        let s = [0.0, 0.5, 1.0];

        let out = path.evaluate_up_to_2nd(&s).unwrap();
        let out3 = path.evaluate_up_to_3rd(&s).unwrap();

        assert_eq!(path.dim(), 2);
        assert_eq!(path.s_min(), 0.0);
        assert_eq!(path.s_max(), 1.0);
        assert_eq!(out.q().len(), 6);
        assert_eq!(out.dq().len(), 6);
        assert_eq!(out.ddq().len(), 6);
        assert!((out.q()[0] - 0.0).abs() < 1.0e-10);
        assert!((out.q()[1] - 0.0).abs() < 1.0e-10);
        assert!((out.q()[2] - 0.5).abs() < 1.0e-10);
        assert!((out.q()[3] - 0.25).abs() < 1.0e-10);
        assert!((out.q()[4] - 1.0).abs() < 1.0e-10);
        assert!((out.q()[5] - 1.0).abs() < 1.0e-10);
        assert_eq!(out3.q().len(), 6);
        assert_eq!(out3.dq().len(), 6);
        assert_eq!(out3.ddq().len(), 6);
        assert_eq!(out3.dddq().len(), 6);
    }

    /// Test purpose: exercise limit sets, path instances, the rows made from
    /// them, raw constraint rows, and buffer trimming exposed to C++.
    #[test]
    fn robot_constraints_smoke() {
        let s = [0.0, 0.5, 1.0];
        let waypoints = [
            0.0, 0.0, //
            0.5, 0.25, //
            1.0, 1.0,
        ];
        let path = path_from_waypoints(
            &waypoints,
            2,
            3,
            2,
            5,
            0.0,
            1.0,
            0,
            0,
            &[],
            0,
            0,
            0,
            &[],
            0,
            0,
            0,
        )
        .unwrap();

        let model = robot_new(2).unwrap();
        assert!(!model.has_inverse_dynamics());
        let model = robot_with_point_mass(model, 2).unwrap();
        let limits = limit_set_new(&model);
        assert!(limits.is_empty().unwrap());
        limits
            .add_kinematic(
                model.config(),
                symmetric_limits(&[(0, 3.0), (1, 3.0), (2, 3.0)]),
            )
            .unwrap();
        limits.add_dynamic(symmetric_limits(&[(3, 3.0)])).unwrap();
        assert!(!limits.is_empty().unwrap());
        let instance = model.track_path(model.config(), &path, &s).unwrap();
        let rows = instance.generate_constraints(&limits).unwrap();

        assert_eq!(model.dim(), 2);
        assert!(model.has_inverse_dynamics());
        assert_eq!(instance.dim().unwrap(), 2);
        assert_eq!(instance.s().unwrap(), &s);
        assert_eq!(instance.idx_s_start().unwrap(), 0);
        assert_eq!(rows.len().unwrap(), 3);
        assert_eq!(rows.idx_s_start().unwrap(), 0);
        assert_eq!(rows.idx_s_end().unwrap(), 3);
        assert_eq!(rows.s_values(0, 3).unwrap().values(), &s);
        assert!(rows.amax_value(1).unwrap().is_finite());

        let replacement = [1.0, 0.8, 1.0];
        let raw = constraints_new(3).unwrap();
        raw.append_s(&s).unwrap();
        raw.add_constraint_1st_vector(&replacement, 0).unwrap();
        assert_eq!(raw.amax_values(0, 3).unwrap().values(), &replacement);

        let zero = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let acc_b = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let max = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        let desc = || ffi::MatrixDescriptor {
            rows: 2,
            cols: 3,
            leading_dim: 2,
            layout: 0,
        };
        raw.add_constraint_2nd(&zero, desc(), &acc_b, desc(), &max, desc(), 0, false)
            .unwrap();
        raw.add_constraint_3rd(
            &zero,
            desc(),
            &zero,
            desc(),
            &acc_b,
            desc(),
            &zero,
            desc(),
            &max,
            desc(),
            0,
            false,
        )
        .unwrap();

        raw.pop_front_n(1).unwrap();
        assert_eq!(raw.idx_s_start().unwrap(), 1);
        raw.pop_back_until(2).unwrap();
        assert_eq!(raw.idx_s_end().unwrap(), 2);
        raw.clear_constraints(false).unwrap();
        assert!(raw.is_empty().unwrap());
    }

    /// Test purpose: solve TOPP2-RA through the Rust bridge and verify returned
    /// second-order profile bounds.
    #[test]
    fn topp2_ra_smoke() {
        let s = [0.0, 0.5, 1.0];
        let amax = [1.0, 1.0, 1.0];

        let constraints = constraints_new(3).unwrap();
        constraints.append_s(&s).unwrap();
        constraints.add_constraint_1st_vector(&amax, 0).unwrap();

        assert_eq!(
            constraints
                .input()
                .topp2_problem_s_len(0, 2, 0.0, 0.0, false, 0.0)
                .unwrap(),
            3
        );

        let reach = constraints
            .input()
            .reach_set2_backward(0, 2, 0.0, 0.0, false, 0.0, 1.0e-8, 1.0e-8, 1.0e-8, 0)
            .unwrap();
        let reach_bi = constraints
            .input()
            .reach_set2_bidirectional(0, 2, 0.0, 0.0, false, 0.0, 1.0e-8, 1.0e-8, 1.0e-8, 0)
            .unwrap();
        let a = constraints
            .input()
            .topp2_ra_solve(0, 2, 0.0, 0.0, false, 0.0, 1.0e-8, 1.0e-8, 1.0e-8, 0)
            .unwrap();

        assert_eq!(reach.a_max().len(), 3);
        assert_eq!(reach.a_min().len(), 3);
        assert_eq!(reach_bi.a_max().len(), 3);
        assert_eq!(reach_bi.a_min().len(), 3);
        assert_eq!(a.values().len(), 3);
        assert!((a.values()[0] - 0.0).abs() < 1.0e-12);
        assert!((a.values()[2] - 0.0).abs() < 1.0e-12);
        assert!(a.values()[1].is_finite());
        assert!(a.values()[1] >= 0.0);
        assert!(a.values()[1] <= 1.0 + 1.0e-8);
    }

    /// Test purpose: solve COPP2-SOCP in normal/expert modes and verify
    /// Clarabel/objective diagnostics at the bridge layer.
    #[test]
    fn copp2_socp_smoke() {
        let s = [0.0, 0.5, 1.0];
        let amax = [1.0, 1.0, 1.0];
        let objectives = [ffi::ObjectiveDescriptor {
            kind: 0,
            weight: 1.0,
            first_offset: 0,
            first_len: 0,
            second_offset: 0,
            second_len: 0,
        }];

        let robot = constraints_new(3).unwrap();
        robot.append_s(&s).unwrap();
        robot.add_constraint_1st_vector(&amax, 0).unwrap();

        assert_eq!(
            robot
                .input()
                .copp2_problem_s_len(0, 2, 0.0, 0.0, false, 0.0, &objectives, &[])
                .unwrap(),
            3
        );

        let a = robot
            .input()
            .copp2_socp_solve(0, 2, 0.0, 0.0, false, 0.0, &objectives, &[], clarabel_default_options())
            .unwrap();
        assert_eq!(a.values().len(), 3);
        assert!((a.values()[0] - 0.0).abs() < 1.0e-8);
        assert!((a.values()[2] - 0.0).abs() < 1.0e-8);
        assert!(a.values()[1].is_finite());

        let expert = robot
            .input()
            .copp2_socp_solve_expert(0, 2, 0.0, 0.0, false, 0.0, &objectives, &[], clarabel_default_options())
            .unwrap();
        assert!(expert.has_a());
        assert_eq!(expert.a().len(), 3);
        assert!(!expert.x().is_empty());
        let status = expert.solver_status();
        assert!(
            status == solver_status_to_bridge(SolverStatus::Solved)
                || status == solver_status_to_bridge(SolverStatus::AlmostSolved)
        );
        assert!(expert.obj_val().is_finite());
        assert!(expert.has_objective_value());
        assert_eq!(expert.objective_terms().len(), 1);
    }

    /// Build the unit-limit two-axis third-order robot used by the
    /// linearization-mode and `amax`-substitute bridge tests.
    fn unit_limit_third_order_robot(n: usize) -> Tracked {
        let dim = 2;
        let s = (0..n)
            .map(|i| i as f64 / (n - 1) as f64)
            .collect::<Vec<_>>();
        let mut q = vec![0.0; dim * n];
        let mut dq = vec![0.0; dim * n];
        let ddq = vec![0.0; dim * n];
        let dddq = vec![0.0; dim * n];
        for (col, s_value) in s.iter().copied().enumerate() {
            q[col * dim] = s_value;
            q[col * dim + 1] = 2.0 * s_value;
            dq[col * dim] = 1.0;
            dq[col * dim + 1] = 2.0;
        }
        let desc = || ffi::MatrixDescriptor {
            rows: dim,
            cols: n,
            leading_dim: dim,
            layout: 0,
        };

        let model = robot_new(dim).unwrap();
        let limits = kinematic_limit_set(&model, &[(0, 1.0), (1, 1.0), (2, 1.0)]);
        let instance = model
            .track_derivatives(
                model.config(),
                &q,
                desc(),
                &dq,
                desc(),
                &ddq,
                desc(),
                true,
                &dddq,
                desc(),
                &s,
            )
            .unwrap();
        Tracked::new(instance, &limits)
    }


    /// Solve zero-boundary TOPP3-LP through the raw bridge.
    fn solve_topp3_lp(
        robot: &Tracked,
        a_linearization: &[f64],
        b_linearization: &[f64],
    ) -> Result<Box<Profile3rdResult>, String> {
        let mut options = clarabel_default_options();
        options.allow_almost_solved = true;
        options.allow_max_iterations = true;
        options.allow_insufficient_progress = true;
        robot.input().topp3_lp_solve(
            0,
            a_linearization,
            b_linearization,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
            1,
            1.0e-10,
            &[],
            false,
            0.0,
            options,
        )
    }

    /// Test purpose: a solved third-order profile can be fed back as
    /// `(a_linearization, b_linearization)` to select the adaptive
    /// linearization mode for TOPP3 and COPP3, and mismatched lengths are
    /// rejected by the Rust problem builders.
    fn check_topp3_linearization_from_profile(
        solve: impl Fn(&Tracked, &[f64], &[f64]) -> Result<Box<Profile3rdResult>, String>,
    ) -> Result<(), String> {
        let n = 7;
        let robot = unit_limit_third_order_robot(n);
        let first = solve(&robot, &vec![1.0; n], &[])?;
        let a_first = first.a().to_vec();
        let b_first = first.b().to_vec();

        let second = solve(&robot, &a_first, &b_first)?;
        assert_eq!(second.a().len(), n);
        assert_eq!(second.b().len(), n);
        assert!(solve(&robot, &a_first, &b_first[..n - 1]).is_err());

        let objectives = [ffi::ObjectiveDescriptor {
            kind: 0,
            weight: 1.0,
            first_offset: 0,
            first_len: 0,
            second_offset: 0,
            second_len: 0,
        }];
        let info = robot.input().copp3_problem_prepare(
            0,
            &a_first,
            &b_first,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
            1,
            1.0e-10,
            &[],
            false,
            0.0,
            &objectives,
            &[],
        )?;
        assert_eq!(info.s_len, n);
        Ok(())
    }

    #[test]
    fn topp3_linearization_mode_from_profile() {
        check_topp3_linearization_from_profile(solve_topp3_lp).unwrap();
    }


    /// Test purpose: every third-order bridge entry point forwards
    /// `b_linearization` to the shared problem builders, so a wrong-length
    /// `b_linearization` is rejected with the core builders' diagnostic.
    #[test]
    fn short_b_linearization_rejected_by_every_third_order_entry() {
        let n = 7;
        let robot = unit_limit_third_order_robot(n);
        let a = vec![1.0; n];
        let b = vec![0.0; n - 1];
        let objectives = [ffi::ObjectiveDescriptor {
            kind: 0,
            weight: 1.0,
            first_offset: 0,
            first_len: 0,
            second_offset: 0,
            second_len: 0,
        }];
        let clarabel = clarabel_default_options;
        let check = |name: &str, error: Option<String>| {
            let message =
                error.unwrap_or_else(|| panic!("{name} accepted a short b_linearization"));
            assert!(message.contains("b_linearization"), "{name}: {message}");
        };

        let r = robot.input();
        let (z, f) = (0.0, 1.0e-10);
        check(
            "topp3_problem_prepare",
            r.topp3_problem_prepare(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0)
                .err(),
        );
        check(
            "topp3_lp_solve",
            r.topp3_lp_solve(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0, clarabel())
                .err(),
        );
        check(
            "topp3_lp_solve_expert",
            r.topp3_lp_solve_expert(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0, clarabel())
                .err(),
        );
        check(
            "topp3_socp_solve",
            r.topp3_socp_solve(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0, clarabel())
                .err(),
        );
        check(
            "topp3_socp_solve_expert",
            r.topp3_socp_solve_expert(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0, clarabel())
                .err(),
        );
        check(
            "copp3_problem_prepare",
            r.copp3_problem_prepare(0, &a, &b, z, z, z, z, 1, 1, f, &[], false, 0.0, &objectives, &[])
                .err(),
        );
        check(
            "copp3_socp_solve",
            r.copp3_socp_solve(
                0,
                &a,
                &b,
                z,
                z,
                z,
                z,
                1,
                1,
                f,
                &[],
                false,
                0.0,
                &objectives,
                &[],
                clarabel(),
            )
            .err(),
        );
        check(
            "copp3_socp_solve_expert",
            r.copp3_socp_solve_expert(
                0,
                &a,
                &b,
                z,
                z,
                z,
                z,
                1,
                1,
                f,
                &[],
                false,
                0.0,
                &objectives,
                &[],
                clarabel(),
            )
            .err(),
        );
    }

    /// Test purpose: fitted waypoint paths expose a smoothing report whose
    /// bounds respect the requested tolerances, interpolated paths do not,
    /// and invalid fitting input becomes a bridge error.
    #[test]
    fn path_from_waypoints_fitting_smoke() {
        let waypoints = [
            0.0, 0.0, //
            0.25, 0.1, //
            0.5, -0.1, //
            0.75, 0.2, //
            1.0, 0.0,
        ];
        let desc = || ffi::MatrixDescriptor {
            rows: 2,
            cols: 5,
            leading_dim: 2,
            layout: 0,
        };
        let config = |tolerance: f64| ffi::SmoothingConfigBridge {
            tolerance,
            has_axes: false,
            has_parameters: false,
            max_refinements: 20,
            max_segments: 20_000,
            out_of_range_mode: 0,
        };

        let path =
            path_from_waypoints_fitting(&waypoints, desc(), config(1.0e-3), &[], &[], &[]).unwrap();
        let report = path.smoothing_report();
        assert!(report.has_report());
        assert_eq!(report.axes(), &[0, 1]);
        assert_eq!(report.max_errors().len(), 2);
        assert!(report.max_errors().iter().all(|&error| error <= 1.0e-3));
        assert!(report.segments() > 0);

        let per_axis = path_from_waypoints_fitting(
            &waypoints,
            desc(),
            ffi::SmoothingConfigBridge {
                has_axes: true,
                has_parameters: true,
                ..config(1.0e-3)
            },
            &[1.0e-2],
            &[1],
            &[2.0, 2.5, 3.0, 3.5, 4.0],
        )
        .unwrap();
        assert_eq!(per_axis.s_min(), 2.0);
        assert_eq!(per_axis.s_max(), 4.0);
        let per_axis_report = per_axis.smoothing_report();
        assert_eq!(per_axis_report.axes(), &[1]);
        assert!(per_axis_report.max_errors()[0] <= 1.0e-2);

        let interpolated = path_from_waypoints(
            &waypoints,
            2,
            5,
            2,
            5,
            0.0,
            1.0,
            0,
            0,
            &[],
            0,
            0,
            0,
            &[],
            0,
            0,
            0,
        )
        .unwrap();
        assert!(!interpolated.smoothing_report().has_report());
        assert!(interpolated.smoothing_report().max_errors().is_empty());

        assert!(
            path_from_waypoints_fitting(&waypoints, desc(), config(0.0), &[], &[], &[]).is_err()
        );
    }

    /// Test purpose: exercise the in-place TOPP3 positivity post-processing
    /// bridge and its invalid-input error path.
    #[test]
    fn force_positive_a_3rd_smoke() {
        let s = [0.0, 0.25, 0.5, 0.75, 1.0];
        let mut a = [1.0; 5];
        let mut b = [0.0; 5];
        assert!(force_positive_a_3rd(&s, &mut a, &mut b, 0, 0, 1.0e-12).unwrap());
        assert_eq!(a, [1.0; 5]);
        assert_eq!(b, [0.0; 5]);

        let mut short_a = [1.0; 3];
        let mut short_b = [0.0; 3];
        assert!(force_positive_a_3rd(&s[..3], &mut short_a, &mut short_b, 0, 0, 1.0e-12).is_err());
    }

    /// Test purpose: TOPP2/TOPP3 violation magnitudes are non-positive for a
    /// feasible profile, positive when `a` exceeds `amax`, and NaN when the
    /// station range or profile lengths are unusable.
    #[test]
    fn exceed_smoke() {
        let s = [0.0, 0.5, 1.0];
        let amax = [1.0, 1.0, 1.0];
        let robot = constraints_new(3).unwrap();
        robot.append_s(&s).unwrap();
        robot.add_constraint_1st_vector(&amax, 0).unwrap();

        let feasible = robot.exceed_topp2(0, &[0.5, 0.5, 0.5]).unwrap();
        assert!(feasible.exceed_1order <= 0.0);
        assert!(feasible.exceed_2order <= 0.0);
        assert!(robot.exceed_topp2(0, &[0.5, 2.0, 0.5]).unwrap().exceed_1order > 0.0);
        assert!(robot.exceed_topp2(5, &[0.5, 0.5]).unwrap().exceed_1order.is_nan());

        let zero_b = [0.0, 0.0, 0.0];
        let feasible = robot
            .exceed_topp3(0, &[0.5, 0.5, 0.5], &zero_b, 0, 0)
            .unwrap();
        assert!(feasible.exceed_1order <= 0.0);
        assert!(feasible.exceed_2order <= 0.0);
        assert!(feasible.exceed_3order <= 0.0);
        assert!(
            robot
                .exceed_topp3(0, &[0.5, 2.0, 0.5], &zero_b, 0, 0)
                .unwrap()
                .exceed_1order
                > 0.0
        );
        assert!(
            robot
                .exceed_topp3(0, &[0.5, 0.5, 0.5], &zero_b[..2], 0, 0)
                .unwrap()
                .exceed_1order
                .is_nan()
        );
    }

    /// Test purpose: `RowsHandle` and `LimitSetHandle` allow concurrent shared
    /// reads while rejecting reentrant/overlapping mutable borrows or reads
    /// during an active mutable borrow.
    #[test]
    fn handle_borrow_guards_prevent_aliasing() {
        let rows = constraints_new(4).unwrap();
        rows.append_s(&[0.0, 0.5, 1.0]).unwrap();

        {
            let r1 = rows.read().unwrap();
            let r2 = rows.read().unwrap();
            assert_eq!(r1.len(), 3);
            assert_eq!(r2.len(), 3);
            assert!(rows.write().is_err());
            let error = rows.append_s(&[1.5]).unwrap_err();
            assert!(
                error.contains("Constraints is currently borrowed"),
                "{error}"
            );
            assert_eq!(rows.len().unwrap(), 3);
        }

        {
            let _w = rows.write().unwrap();
            assert!(rows.read().is_err());
            assert!(rows.write().is_err());
            let error = rows.len().unwrap_err();
            assert!(
                error.contains("Constraints is currently mutably borrowed"),
                "{error}"
            );
            assert!(rows.append_s(&[1.5]).is_err());
        }

        assert_eq!(rows.len().unwrap(), 3);

        let robot = robot_new(2).unwrap();
        let limits = limit_set_new(&robot);
        let path = waypoint_path();
        let instance = robot
            .track_path(robot.config(), &path, &[0.0, 1.0])
            .unwrap();
        {
            let _r = limits.limits.read().unwrap();
            let error = limits
                .add_kinematic(robot.config(), symmetric_limits(&[(0, 1.0)]))
                .unwrap_err();
            assert!(error.contains("LimitSet is currently borrowed"), "{error}");
            assert!(limits.is_empty().unwrap());
            assert_eq!(
                instance.generate_constraints(&limits).unwrap().len().unwrap(),
                2
            );
        }
        {
            let _w = limits.limits.write().unwrap();
            let error = limits.is_empty().unwrap_err();
            assert!(
                error.contains("LimitSet is currently mutably borrowed"),
                "{error}"
            );
            assert!(instance.generate_constraints(&limits).is_err());
            assert!(rows.add_limits(&limits, &instance).is_err());
            assert!(limits.duplicate().is_err());
        }
        limits
            .add_kinematic(robot.config(), symmetric_limits(&[(0, 1.0)]))
            .unwrap();
        assert!(!limits.is_empty().unwrap());
    }

    /// Test purpose: lock the string protocol between `copp_error_to_bridge_message`
    /// and `bindings/cpp/include/copp/core.hpp::detail::status_from_bridge_message`.
    #[test]
    fn copp_error_bridge_status_protocol() {
        use crate::diag::CoppError;

        fn classify(msg: &str) -> &'static str {
            if let Some(colon) = msg.find(": ") {
                let prefix = &msg[..colon];
                if prefix.ends_with(" reported an infeasibility") {
                    return "infeasible";
                }
                if prefix.ends_with(" reported an unboundedness") {
                    return "unbounded";
                }
                if prefix.ends_with(" reported an error in Clarabel solver")
                    || prefix.ends_with(" reported an error")
                {
                    return "solver_error";
                }
            }
            if msg.contains(" reported a failure in Clarabel solver with status ") {
                return "solver_error";
            }
            "invalid_input"
        }

        assert_eq!(
            classify(&copp_error_to_bridge_message(CoppError::Infeasible(
                "topp2_ra".into(),
                "empty interval".into()
            ))),
            "infeasible"
        );
        assert_eq!(
            classify(&copp_error_to_bridge_message(CoppError::Unbounded(
                "topp2_ra".into(),
                "unbounded forward pass".into()
            ))),
            "unbounded"
        );
        assert_eq!(
            classify(&copp_error_to_bridge_message(
                CoppError::ClarabelSolverStatus("copp2_socp".into(), SolverStatus::MaxIterations,)
            )),
            "solver_error"
        );
        assert_eq!(
            classify(&copp_error_to_bridge_message(CoppError::Other(
                "topp3_lp".into(),
                "E-LP-10".into()
            ))),
            "solver_error"
        );
        assert_eq!(
            classify(&copp_error_to_bridge_message(CoppError::InvalidInput(
                "topp3_lp".into(),
                "foo reported an error: bar".into()
            ))),
            "invalid_input"
        );
        assert_eq!(
            classify(&copp_error_to_bridge_message(CoppError::InvalidOptions(
                "topp2_ra".into(),
                "bad tol".into()
            ))),
            "invalid_input"
        );
    }

    #[test]
    fn constructors_reject_excessive_sizes_without_panic() {
        let err = match constraints_new(1usize << 50) {
            Ok(_) => panic!("expected excessive capacity to fail"),
            Err(error) => error,
        };
        assert!(!err.is_empty());

        let dim_err = match robot_new(1usize << 30) {
            Ok(_) => panic!("expected excessive dim to fail"),
            Err(error) => error,
        };
        assert!(dim_err.contains("exceeds maximum supported dimension"));
        assert!(expect_err(robot_new(0)).contains("must be positive"));
        assert!(expect_err(robot_new_with_inverse_dynamics(UniquePtr::null())).contains("null"));
    }

    /// Test purpose: a robot without dynamics has no torques, and point masses
    /// attach `tau = ddq` only with the dimension of the robot and before its
    /// first path instance.
    #[test]
    fn point_masses_give_the_torques() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let plain = robot_new(2).unwrap();
        assert!(!plain.has_inverse_dynamics());
        let torque = limit_set_new(&plain);
        torque.add_dynamic(symmetric_limits(&[(3, 3.0)])).unwrap();
        let instance = plain.track_path(plain.config(), &path, &s).unwrap();
        let error = expect_err(instance.generate_constraints(&torque));
        assert!(error.contains("for a torque limit need dynamics"), "{error}");
        let error = expect_err(robot_with_point_mass(plain, 2));
        assert!(error.contains("a path instance of the robot exists"), "{error}");
        drop(instance);

        let error = expect_err(robot_with_point_mass(robot_new(2).unwrap(), 3));
        assert!(error.contains("the dynamics have 3 joints, but the robot has 2"), "{error}");

        let robot = robot_with_point_mass(robot_new(2).unwrap(), 2).unwrap();
        assert!(robot.has_inverse_dynamics());
        let torque = limit_set_new(&robot);
        torque.add_dynamic(symmetric_limits(&[(3, 3.0)])).unwrap();
        let instance = robot.track_path(robot.config(), &path, &s).unwrap();
        assert_eq!(instance.generate_constraints(&torque).unwrap().len().unwrap(), 3);
    }

    /// Test purpose: a path instance keeps the robot model and the path alive,
    /// and one instance serves any number of limit sets, none of which the
    /// rows made from it change.
    #[test]
    fn instances_share_the_robot_and_serve_many_limit_sets() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let robot = robot_new(2).unwrap();
        let loose = kinematic_limit_set(&robot, &[(0, 3.0)]);
        let tight = kinematic_limit_set(&robot, &[(0, 1.0)]);

        let instance = robot.track_path(robot.config(), &path, &s).unwrap();
        let expected = path.evaluate_up_to_2nd(&[0.25]).unwrap().q().to_vec();
        drop(robot);
        drop(path);
        assert_eq!(instance.dim().unwrap(), 2);
        assert_eq!(instance.s().unwrap(), &s);
        let config = instance.source().unwrap();
        let eval = instance.eval(config, &[0.25]).unwrap();
        assert_eq!((eval.rows(), eval.cols()), (2, 1));
        assert_eq!(eval.q(), expected.as_slice());

        let amax = |limits: &LimitSetHandle| {
            let rows = instance.generate_constraints(limits).unwrap();
            assert_eq!(rows.len().unwrap(), 3);
            rows.amax_value(1).unwrap()
        };
        let (loose_amax, tight_amax) = (amax(&loose), amax(&tight));
        assert!(tight_amax < loose_amax && loose_amax.is_finite());

        // A copy of a set holds the same limits and changes on its own.
        let copy = loose.duplicate().unwrap();
        assert_eq!(amax(&copy), loose_amax);
        copy.add_kinematic(config, symmetric_limits(&[(0, 1.0)]))
            .unwrap();
        assert_eq!(amax(&copy), tight_amax);
        assert_eq!(amax(&loose), loose_amax);
    }

    /// Test purpose: a robot takes dynamics only from a callback that exists,
    /// and only while no path instance shares its model.
    #[test]
    fn dynamics_are_attached_before_the_first_instance() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let robot = robot_new(2).unwrap();
        let error = expect_err(robot_with_inverse_dynamics(robot, UniquePtr::null()));
        assert!(error.contains("inverse_dynamics callback is null"), "{error}");

        let robot = robot_new(2).unwrap();
        let instance = robot.track_path(robot.config(), &path, &s).unwrap();
        let error = expect_err(robot_with_inverse_dynamics(robot, UniquePtr::null()));
        assert!(error.contains("a path instance of the robot exists"), "{error}");
        // The instance keeps the model of the released handle.
        assert_eq!(instance.dim().unwrap(), 2);
    }

    /// Test purpose: a limit set keeps its limits when an addition fails, and
    /// a later addition tightens the rows made from it.
    #[test]
    fn limit_set_add_is_atomic_on_error() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let robot = robot_with_point_mass(robot_new(2).unwrap(), 2).unwrap();
        let config = robot.config();
        let limits = kinematic_limit_set(&robot, &[(0, 3.0)]);
        let instance = robot.track_path(config, &path, &s).unwrap();
        let amax = |limits: &LimitSetHandle| {
            let rows = instance.generate_constraints(limits).unwrap();
            rows.amax_values(0, 3).unwrap().values().to_vec()
        };
        let before = amax(&limits);

        let mut wrong_length = limits_new();
        wrong_length
            .set_per_component(0, 0, &[1.0, 1.0, 1.0])
            .unwrap();
        wrong_length.set_constant(0, 1, -1.0).unwrap();
        assert!(limits.add_kinematic(config, wrong_length).is_err());
        assert_eq!(amax(&limits), before);

        let mut wrong_sign = limits_new();
        wrong_sign.set_constant(0, 0, 1.0).unwrap();
        wrong_sign.set_constant(0, 1, 1.0).unwrap();
        assert!(limits.add_kinematic(config, wrong_sign).is_err());
        assert_eq!(amax(&limits), before);

        let mut half = limits_new();
        half.set_constant(0, 0, 1.0).unwrap();
        let error = limits.add_kinematic(config, half).unwrap_err();
        assert!(error.contains("set both `max` and `min`"), "{error}");

        let mut torque_length = limits_new();
        torque_length.set_per_component(3, 0, &[1.0]).unwrap();
        torque_length.set_constant(3, 1, -1.0).unwrap();
        assert!(limits.add_dynamic(torque_length).is_err());
        assert_eq!(amax(&limits), before);

        limits
            .add_kinematic(config, symmetric_limits(&[(0, 0.5)]))
            .unwrap();
        assert!(amax(&limits)[1] < before[1]);
        limits.add_dynamic(symmetric_limits(&[(3, 3.0)])).unwrap();
        assert_eq!(amax(&limits).len(), 3);
    }

    /// Test purpose: constant, per-component, per-station, and piecewise bounds
    /// with the same values give the same rows, and malformed bounds are
    /// rejected.
    #[test]
    fn bound_kinds_compile_the_same_rows() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let robot = robot_new(2).unwrap();
        let instance = robot.track_path(robot.config(), &path, &s).unwrap();
        let rows_with = |bounds: Box<LimitsBridge>| {
            let limits = limit_set_new(&robot);
            limits.add_kinematic(robot.config(), bounds).unwrap();
            let rows = instance.generate_constraints(&limits).unwrap();
            rows.amax_values(0, 3).unwrap().values().to_vec()
        };

        let constant = rows_with(symmetric_limits(&[(0, 1.5)]));
        let mut per_component = limits_new();
        per_component.set_per_component(0, 0, &[1.5, 1.5]).unwrap();
        per_component
            .set_per_component(0, 1, &[-1.5, -1.5])
            .unwrap();
        let mut piecewise = limits_new();
        piecewise.set_piecewise(0, 0, &[0.0, 1.0], &[1.5]).unwrap();
        piecewise.set_piecewise(0, 1, &[0.0, 1.0], &[-1.5]).unwrap();
        let desc = |cols: usize| ffi::MatrixDescriptor {
            rows: 2,
            cols,
            leading_dim: 2,
            layout: 0,
        };
        let mut per_station = limits_new();
        per_station
            .set_per_station(0, 0, &[1.5; 6], desc(3))
            .unwrap();
        per_station
            .set_per_station(0, 1, &[-1.5; 6], desc(3))
            .unwrap();
        assert!(constant[1].is_finite());
        assert_eq!(rows_with(per_component), constant);
        assert_eq!(rows_with(piecewise), constant);
        assert_eq!(rows_with(per_station), constant);

        // A per-station bound fits only an instance with as many stations as
        // it has columns.
        let mut two_stations = limits_new();
        two_stations
            .set_per_station(0, 0, &[1.5; 4], desc(2))
            .unwrap();
        two_stations
            .set_per_station(0, 1, &[-1.5; 4], desc(2))
            .unwrap();
        let limits = limit_set_new(&robot);
        limits.add_kinematic(robot.config(), two_stations).unwrap();
        let error = expect_err(instance.generate_constraints(&limits));
        assert!(
            error.contains("the matrix has 2 columns, but the path instance has 3 stations"),
            "{error}"
        );

        let mut limits = limits_new();
        assert!(limits.set_piecewise(0, 0, &[0.0], &[]).is_err());
        assert!(limits.set_piecewise(0, 0, &[1.0, 0.0], &[1.0]).is_err());
        assert!(limits.set_per_station(0, 0, &[1.5; 4], desc(3)).is_err());
        assert!(limits
            .set_constant(200, 0, 1.0)
            .unwrap_err()
            .contains("unsupported limit field id 200"));
        assert!(limits
            .set_constant(0, 2, 1.0)
            .unwrap_err()
            .contains("unsupported bound side id 2"));
        let error = limits.set_function(1, 1, UniquePtr::null()).unwrap_err();
        assert!(
            error.contains("component_acceleration: the min bound function is null"),
            "{error}"
        );
    }

    /// Test purpose: constraint rows grow batch by batch through `add_limits`,
    /// take more rows on stations that exist, and stay unchanged when an
    /// instance fits neither; instances are renumbered, evaluate their path,
    /// and are not touched by what happens to the rows.
    #[test]
    fn constraints_grow_by_batches_and_instances_evaluate() {
        let path = waypoint_path();
        let robot = robot_new(2).unwrap();
        let config = robot.config();
        let limits = kinematic_limit_set(&robot, &[(0, 3.0), (1, 3.0)]);
        let track = |s: &[f64], idx_s_start: usize| {
            let instance = robot.track_path(config, &path, s).unwrap();
            instance_with_idx_s_start(instance, idx_s_start).unwrap()
        };

        // Two batches: the stations 0..3 and 3..6.
        let rows = constraints_new(0).unwrap();
        let first = track(&[0.0, 0.2, 0.4], 0);
        rows.add_limits(&limits, &first).unwrap();
        assert_eq!(
            (rows.idx_s_start().unwrap(), rows.idx_s_end().unwrap()),
            (0, 3)
        );
        // Numbered from 0, the next batch names stations that exist, at other
        // path parameters.
        assert!(rows
            .add_limits(&limits, &track(&[0.6, 0.7, 0.8], 0))
            .is_err());
        let second = track(&[0.6, 0.7, 0.8], rows.idx_s_end().unwrap());
        assert_eq!(second.idx_s_start().unwrap(), 3);
        rows.add_limits(&limits, &second).unwrap();
        assert_eq!(
            rows.s_values(0, 6).unwrap().values(),
            &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8]
        );

        // Batches that go back in `s` or leave a gap in the ids are rejected.
        assert!(rows.add_limits(&limits, &track(&[0.7, 0.9], 6)).is_err());
        let error = rows
            .add_limits(&limits, &track(&[0.9, 1.0], 8))
            .unwrap_err();
        assert!(error.contains("PathInstance::with_idx_s_start"), "{error}");
        assert_eq!(rows.len().unwrap(), 6);

        // More rows on the stations 1 and 2 only: the stricter limit holds
        // there.
        let before = rows.amax_values(0, 6).unwrap().values().to_vec();
        let slow = kinematic_limit_set(&robot, &[(0, 0.5)]);
        rows.add_limits(&slow, &track(&[0.2, 0.4], 1)).unwrap();
        let after = rows.amax_values(0, 6).unwrap().values().to_vec();
        assert_eq!(rows.len().unwrap(), 6);
        assert!(after[1] < before[1] && after[2] < before[2]);
        assert_eq!((after[0], &after[3..]), (before[0], &before[3..]));

        // A problem takes the rows alone, or with an instance that covers its
        // stations.
        assert_eq!(
            rows.input()
                .topp2_problem_s_len(1, 4, 0.0, 0.0, false, 0.0)
                .unwrap(),
            4
        );
        assert_eq!(
            paired(&second, &rows)
                .topp2_problem_s_len(3, 5, 0.0, 0.0, false, 0.0)
                .unwrap(),
            3
        );
        assert!(paired(&first, &rows)
            .topp2_problem_s_len(1, 4, 0.0, 0.0, false, 0.0)
            .is_err());

        // Stations drop from the front of the rows; the instances stay.
        rows.pop_front_n(2).unwrap();
        assert_eq!(
            (rows.idx_s_start().unwrap(), rows.idx_s_end().unwrap()),
            (2, 6)
        );
        assert_eq!(first.s().unwrap(), &[0.0, 0.2, 0.4]);

        // A continuous path is evaluated anywhere in its range, in any order.
        let eval = first.eval(config, &[1.0, 0.5]).unwrap();
        let want = path.evaluate_up_to_3rd(&[1.0, 0.5]).unwrap();
        assert_eq!((eval.rows(), eval.cols()), (2, 2));
        assert!(eval.has_dddq());
        assert_eq!(eval.q(), want.q());
        assert_eq!(eval.dq(), want.dq());
        assert_eq!(eval.ddq(), want.ddq());
        assert_eq!(eval.dddq(), want.dddq());
        assert!(first.eval(config, &[1.5]).is_err());

        // Derivatives without `dddq` are read back only at their stations,
        // and a jerk limit cannot use them.
        let desc = |cols: usize| ffi::MatrixDescriptor {
            rows: 2,
            cols,
            leading_dim: 2,
            layout: 0,
        };
        let empty = || ffi::MatrixDescriptor {
            rows: 0,
            cols: 0,
            leading_dim: 0,
            layout: 0,
        };
        let q = [0.0, 0.0, 1.0, 2.0];
        let dq = [1.0, 2.0, 1.0, 2.0];
        let ddq = [0.0; 4];
        let sampled = |dq_cols: usize| {
            robot.track_derivatives(
                config,
                &q,
                desc(2),
                &dq[..2 * dq_cols],
                desc(dq_cols),
                &ddq,
                desc(2),
                false,
                &[],
                empty(),
                &[0.0, 1.0],
            )
        };
        assert!(sampled(1).is_err());
        let sampled = sampled(2).unwrap();
        assert_eq!(sampled.s().unwrap(), &[0.0, 1.0]);
        let at_station = sampled.eval(config, &[1.0]).unwrap();
        assert_eq!(at_station.q(), &q[2..]);
        assert!(!at_station.has_dddq());
        assert!(at_station.dddq().is_empty());
        assert!(sampled.eval(config, &[0.5]).is_err());
        assert_eq!(
            sampled.generate_constraints(&limits).unwrap().len().unwrap(),
            2
        );
        let jerk = kinematic_limit_set(&robot, &[(2, 1.0)]);
        assert!(sampled.generate_constraints(&jerk).is_err());

        // The regularity check reads the stations of the instance, with the
        // tolerance that moves along with it.
        let default_tol = crate::constraints::DEFAULT_PATH_REGULARITY_TOL;
        assert_eq!(second.path_regularity_tol().unwrap(), default_tol);
        second.check_path_regularity(3, 3, 2, default_tol).unwrap();
        assert!(second.check_path_regularity(2, 3, 2, default_tol).is_err());
        assert!(second.check_path_regularity(3, 3, 4, default_tol).is_err());
        let second = instance_with_path_regularity_tol(second, f64::INFINITY).unwrap();
        assert_eq!(second.path_regularity_tol().unwrap(), f64::INFINITY);
        assert_eq!(second.idx_s_start().unwrap(), 3);
        assert!(instance_with_path_regularity_tol(second, -1.0).is_err());
        assert!(instance_with_idx_s_start(first, usize::MAX).is_err());

        // The empty handle stands only for "no path instance".
        let none = instance_none();
        assert!(expect_err(none.dim()).contains("needs a path instance"));
        assert!(none.s().is_err());
        assert!(none.generate_constraints(&limits).is_err());
        assert!(rows.add_limits(&limits, &none).is_err());
        assert!(instance_with_idx_s_start(none, 0).is_err());
    }

    /// Test purpose: torque objectives take their coefficients from the path
    /// instance of the input or from coefficients given by hand, and are
    /// rejected with the core diagnostic when the input has neither or the
    /// robot has no dynamics.
    #[test]
    fn torque_objectives_need_an_instance_or_coefficients() {
        let s: Vec<f64> = (0..=20).map(|i| f64::from(i) / 20.0).collect();
        let path = waypoint_path();
        let robot = robot_with_point_mass(robot_new(2).unwrap(), 2).unwrap();
        assert!(robot.has_inverse_dynamics());
        let limits = kinematic_limit_set(&robot, &[(0, 3.0), (1, 3.0)]);
        let tracked = Tracked::new(
            robot.track_path(robot.config(), &path, &s).unwrap(),
            &limits,
        );
        let normalize = [1.0, 1.0];
        let thermal = [ffi::ObjectiveDescriptor {
            kind: 2,
            weight: 1.0,
            first_offset: 0,
            first_len: 2,
            second_offset: 0,
            second_len: 0,
        }];
        let s_len = |input: ffi::ProblemInputBridge<'_>, idx_s_final: usize| {
            input.copp2_problem_s_len(0, idx_s_final, 0.0, 0.0, false, 0.0, &thermal, &normalize)
        };
        assert_eq!(s_len(tracked.input(), 2).unwrap(), 3);

        // A robot without dynamics has no torques, on its instance either.
        let plain = robot_new(2).unwrap();
        let plain_limits = kinematic_limit_set(&plain, &[(0, 3.0), (1, 3.0)]);
        let plain_tracked = Tracked::new(
            plain.track_path(plain.config(), &path, &s).unwrap(),
            &plain_limits,
        );
        let error = s_len(plain_tracked.input(), 2).unwrap_err();
        assert!(error.contains("for a torque objective need dynamics"), "{error}");
        let error = expect_err(plain_tracked.instance.torque_coefficients(0, 3));
        assert!(error.contains("for torque coefficients need dynamics"), "{error}");

        // The rows alone carry no dynamics.
        let error = s_len(tracked.rows.input(), 2).unwrap_err();
        assert!(
            error.contains("build the problem on a path instance"),
            "{error}"
        );

        // The coefficients of the instance serve the rows alone, on the
        // stations they cover.
        let torque = tracked.instance.torque_coefficients(0, 3).unwrap();
        assert_eq!(
            (torque.idx_s_start(), torque.len(), torque.dim()),
            (0, 3, 2)
        );
        assert_eq!(torque.a().len(), 6);
        assert!(tracked.instance.torque_coefficients(19, 3).is_err());
        let with_torque = |torque: &'_ TorqueHandle, idx_s_final: usize| {
            let input = ffi::ProblemInputBridge {
                rows: &tracked.rows,
                instance: &NO_INSTANCE,
                torque,
            };
            s_len(input, idx_s_final)
        };
        // Second-order torque terms live on the intervals between stations:
        // three columns serve four stations, not five.
        assert_eq!(with_torque(&torque, 3).unwrap(), 4);
        let error = with_torque(&torque, 4).unwrap_err();
        assert!(
            error.contains("the torque coefficients cover stations [0, 3), not [0, 4)"),
            "{error}"
        );

        // A solver reads them as it reads those of the instance.
        let solve = |input: ffi::ProblemInputBridge<'_>| {
            let options = clarabel_default_options();
            input.copp2_socp_solve(0, 3, 0.0, 0.0, false, 0.0, &thermal, &normalize, options)
        };
        let from_instance = solve(tracked.input()).unwrap();
        let from_coefficients = solve(ffi::ProblemInputBridge {
            rows: &tracked.rows,
            instance: &NO_INSTANCE,
            torque: &torque,
        })
        .unwrap();
        assert_eq!(from_instance.values().len(), 4);
        assert_eq!(from_coefficients.values(), from_instance.values());

        // Coefficients made by hand are checked and copied.
        let desc = |cols: usize| ffi::MatrixDescriptor {
            rows: 2,
            cols,
            leading_dim: 2,
            layout: 0,
        };
        let (a, b, g) = ([1.0, 2.0, 1.0, 2.0], [0.5; 4], [0.0; 4]);
        let made = torque_coefficients_new(7, &a, desc(2), &b, desc(2), &g, desc(2)).unwrap();
        assert_eq!((made.idx_s_start(), made.len(), made.dim()), (7, 2, 2));
        let copy = made.duplicate();
        drop(made);
        assert_eq!((copy.a(), copy.b(), copy.g()), (&a[..], &b[..], &g[..]));
        assert!(torque_coefficients_new(0, &a, desc(2), &b[..2], desc(1), &g, desc(2)).is_err());
        let mut not_finite = a;
        not_finite[1] = f64::NAN;
        assert!(
            torque_coefficients_new(0, &not_finite, desc(2), &b, desc(2), &g, desc(2)).is_err()
        );

        // The empty handle reads as no coefficients.
        let none = torque_none();
        assert_eq!((none.idx_s_start(), none.len(), none.dim()), (0, 0, 0));
        assert!(none.a().is_empty() && none.b().is_empty() && none.g().is_empty());
        assert!(with_torque(&none, 2).is_err());
    }

    /// Test purpose: third-order problems validate `amax_substitute` with the
    /// core builders' diagnostics, and an empty one keeps the row bounds.
    #[test]
    fn amax_substitute_is_validated() {
        let n = 7;
        let robot = unit_limit_third_order_robot(n);
        let a = vec![1.0; n];
        let (z, f) = (0.0, 1.0e-10);
        let input = robot.input();
        let prepare =
            |amax: &[f64]| input.topp3_problem_prepare(0, &a, &[], z, z, z, z, 1, 1, f, amax, false, 0.0);

        assert_eq!(prepare(&[]).unwrap().s_len, n);
        assert_eq!(prepare(&vec![0.5; n]).unwrap().s_len, n);
        let error = expect_err(prepare(&vec![0.5; n - 1]));
        assert!(
            error.contains("the amax substitute has 6 values, but the problem has 7 stations"),
            "{error}"
        );
        let mut negative = vec![0.5; n];
        negative[3] = -1.0;
        let error = expect_err(prepare(&negative));
        assert!(error.contains("NaN or negative at station 3"), "{error}");

        let objectives = [ffi::ObjectiveDescriptor {
            kind: 0,
            weight: 1.0,
            first_offset: 0,
            first_len: 0,
            second_offset: 0,
            second_len: 0,
        }];
        assert!(input
            .copp3_problem_prepare(0, &a, &[], z, z, z, z, 1, 1, f, &[0.5; 2], false, 0.0, &objectives, &[])
            .is_err());
    }

    /// Test purpose: a space handle is accepted only with the robot that made
    /// it: the handle of another robot, the empty handle, and a handle that
    /// names no space of the robot are rejected.
    #[test]
    fn spaces_are_checked_against_their_robot() {
        let s = [0.0, 0.5, 1.0];
        let path = waypoint_path();
        let robot = robot_new(2).unwrap();
        let other = robot_new(2).unwrap();
        let config = robot.config();
        assert_eq!((config.index, config.components), (0, 2));
        assert_ne!(config.robot, 0);
        assert_ne!(config.robot, other.config().robot);

        let limits = limit_set_new(&robot);
        let instance = robot.track_path(config, &path, &s).unwrap();
        let source = instance.source().unwrap();
        assert_eq!(
            (source.robot, source.index, source.components),
            (config.robot, 0, 2)
        );

        let empty = ffi::SpaceBridge {
            robot: 0,
            index: 0,
            components: 0,
        };
        let made_up = ffi::SpaceBridge {
            components: 3,
            ..config
        };
        for (space, message) in [
            (other.config(), "belongs to another robot"),
            (empty, "names no space"),
            (made_up, "does not name a space of this robot"),
        ] {
            let error = limits
                .add_kinematic(space, symmetric_limits(&[(0, 1.0)]))
                .unwrap_err();
            assert!(error.contains(message), "{error}");
            let error = expect_err(robot.track_path(space, &path, &s));
            assert!(error.contains(message), "{error}");
            let error = expect_err(instance.eval(space, &[0.5]));
            assert!(error.contains(message), "{error}");
        }
        assert!(limits.is_empty().unwrap());

        // A limit set serves only the paths of its robot.
        limits
            .add_kinematic(config, symmetric_limits(&[(0, 1.0)]))
            .unwrap();
        let foreign = other.track_path(other.config(), &path, &s).unwrap();
        let error = expect_err(foreign.generate_constraints(&limits));
        assert!(
            error.contains("the limit set belongs to another robot"),
            "{error}"
        );
    }
}
