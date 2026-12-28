    // Sequential convex programming (SCP) over a whole station interval. This
    // file is part of the body of MexFunction: the main file includes it in
    // its public section, and dispatch_command calls dispatch_scp before it
    // reports an unknown command.
    //
    // Commands:
    //   scp_solver_create(problem, idx_s_start, idx_s_final, a_ref, a_start,
    //                     a_final, b_start, b_final, num_stationary_max_start,
    //                     num_stationary_max_end, a_linearization_floor,
    //                     <8 objective arrays>, path_regularity_tol)
    //       Create a solver that keeps its reference profile and its last
    //       result. Station ids count from zero. An empty a_ref lets the
    //       first solve create the reference, and empty objective arrays
    //       minimize time with weight 1.
    //   scp_solver_topp3_lp(solver_id, problem, <4 SCP options>,
    //                       update_reference, <Clarabel options>)
    //   scp_solver_topp3_socp(solver_id, problem, <4 SCP options>,
    //                         update_reference, <Clarabel options>)
    //       Solve with TOPP3-LP or TOPP3-SOCP and return the result struct.
    //   scp_solver_copp3_socp(solver_id, problem, <4 SCP options>,
    //                         update_reference, <8 objective arrays>,
    //                         <Clarabel options>)
    //       Solve with COPP3-SOCP; empty objective arrays use the objectives
    //       of the solver.
    //   scp_solver_a_ref(solver_id)
    //       Return [present, a_ref]: the reference of the next solve.
    //   scp_solver_result(solver_id)
    //       Return [present, result]: the result of the last solve.
    //
    // A problem is [instance_id, constraints_id], as for the solvers of the
    // main file. The SCP options are max_iterations, objective_rel_tol ([]
    // turns this stopping rule off), consecutive_hits, and amax_substitute.
    // A result struct has the fields a, b, num_stationary, iterations, and
    // stop_reason.

    class CoppScpResultGuard
    {
    public:
        // Owned SCP result. The destructor releases its profile exactly once
        // after it has been copied into MATLAB arrays.
        CoppScpResult value{{{nullptr, 0, 0}, {nullptr, 0, 0}, 0, 0}, 0, COPP_SCP_STOP_REASON_ITERATION_LIMIT};

        ~CoppScpResultGuard()
        {
            if (profile_3rd_non_empty(value.profile))
            {
                copp_scp_result_free(value);
            }
        }

        CoppScpResultGuard() = default;
        CoppScpResultGuard(const CoppScpResultGuard &) = delete;
        CoppScpResultGuard &operator=(const CoppScpResultGuard &) = delete;
    };

    bool dispatch_scp(const std::string &command, ArgumentList &outputs, ArgumentList &inputs)
    {
        if (command == "scp_solver_create")
        {
            ensure_mex_pinned();
            scp_solver_create(outputs, inputs);
            return true;
        }
        if (command == "scp_solver_topp3_lp")
        {
            ensure_mex_pinned();
            scp_solver_topp3(outputs, inputs, false);
            return true;
        }
        if (command == "scp_solver_topp3_socp")
        {
            ensure_mex_pinned();
            scp_solver_topp3(outputs, inputs, true);
            return true;
        }
        if (command == "scp_solver_copp3_socp")
        {
            ensure_mex_pinned();
            scp_solver_copp3_socp(outputs, inputs);
            return true;
        }
        if (command == "scp_solver_a_ref")
        {
            ensure_mex_pinned();
            scp_solver_a_ref(outputs, inputs);
            return true;
        }
        if (command == "scp_solver_result")
        {
            ensure_mex_pinned();
            scp_solver_result(outputs, inputs);
            return true;
        }
        return false;
    }

    ObjectiveStorage copy_optional_objectives(ArgumentList inputs, std::size_t offset)
    {
        // Empty objective kinds pass no objectives: the solver then uses its
        // own, or time with weight 1.
        if (inputs[offset].isEmpty())
        {
            return ObjectiveStorage{};
        }
        return copy_objectives(
            inputs[offset],
            inputs[offset + 1],
            inputs[offset + 2],
            inputs[offset + 3],
            inputs[offset + 4],
            inputs[offset + 5],
            inputs[offset + 6],
            inputs[offset + 7]);
    }

    static const CoppObjective *objective_data(const ObjectiveStorage &objectives)
    {
        return objectives.objectives.empty() ? nullptr : objectives.objectives.data();
    }

    CoppScpOptions copy_scp_options(ArgumentList inputs, std::size_t offset)
    {
        // Mirrors copp.solver.scp.ScpOptions; the C functions check the
        // values.
        CoppScpOptions options{};
        const CoppStatus status = copp_scp_default_options(&options);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        options.max_iterations = copy_size_scalar(inputs[offset], "max_iterations");
        if (inputs[offset + 1].isEmpty())
        {
            options.has_objective_rel_tol = 0;
        }
        else
        {
            options.has_objective_rel_tol = 1;
            options.objective_rel_tol = copy_real_scalar(inputs[offset + 1], "objective_rel_tol");
        }
        options.consecutive_hits = copy_size_scalar(inputs[offset + 2], "consecutive_hits");
        options.amax_substitute = copy_bool_scalar(inputs[offset + 3], "amax_substitute") ? 1 : 0;
        return options;
    }

    Array scp_result_output(const CoppScpResult &result)
    {
        matlab::data::StructArray out = factory_.createStructArray(
            {1, 1}, {"a", "b", "num_stationary", "iterations", "stop_reason"});
        out[0]["a"] = column_vector_output(result.profile.a);
        out[0]["b"] = column_vector_output(result.profile.b);
        out[0]["num_stationary"] = factory_.createArray<double>(
            {1, 2},
            {static_cast<double>(result.profile.num_stationary_start),
             static_cast<double>(result.profile.num_stationary_end)});
        out[0]["iterations"] = factory_.createScalar(static_cast<double>(result.iterations));
        out[0]["stop_reason"] = create_utf8_scalar(
            result.stop_reason == COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE ? "objective_tolerance"
                                                                           : "iteration_limit");
        return out;
    }

    void scp_solver_create(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 21, "scp_solver_create");
        require_output_count_at_least(outputs, 1, "scp_solver_create");
        require_output_count_at_most(outputs, 1, "scp_solver_create");

        const auto rows = borrow_problem(inputs[1]);
        const std::vector<double> a_ref = copy_real_vector(inputs[4], "a_ref");
        const ObjectiveStorage objectives = copy_optional_objectives(inputs, 12);

        CoppScpSolverSettings settings{};
        settings.instance = rows.instance;
        settings.constraints = rows.constraints;
        settings.idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        settings.idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        settings.a_ref = CoppSliceF64{slice_data(a_ref), a_ref.size()};
        settings.a_start = copy_real_scalar(inputs[5], "a_start");
        settings.a_final = copy_real_scalar(inputs[6], "a_final");
        settings.b_start = copy_real_scalar(inputs[7], "b_start");
        settings.b_final = copy_real_scalar(inputs[8], "b_final");
        settings.num_stationary_max_start = copy_size_scalar(inputs[9], "num_stationary_max_start");
        settings.num_stationary_max_end = copy_size_scalar(inputs[10], "num_stationary_max_end");
        settings.a_linearization_floor = copy_real_scalar(inputs[11], "a_linearization_floor");
        settings.objectives = objective_data(objectives);
        settings.num_objectives = objectives.objectives.size();
        set_path_regularity_tol(settings, inputs[20]);

        CoppScpSolver *solver = nullptr;
        const CoppStatus status = copp_scp_solver_create(settings, &solver);
        if (status != COPP_STATUS_OK)
        {
            if (solver != nullptr)
            {
                copp_scp_solver_free(solver);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(HandleKind::ScpSolver, solver);
    }

    void scp_solver_topp3(ArgumentList outputs, ArgumentList inputs, bool socp)
    {
        const char *name = socp ? "scp_solver_topp3_socp" : "scp_solver_topp3_lp";
        require_input_count(inputs, 8 + kClarabelOptionsArgCount, name);
        require_output_count_at_least(outputs, 1, name);
        require_output_count_at_most(outputs, 1, name);

        const auto id = copy_handle_id(inputs[1], "solver_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::ScpSolver);
        const auto rows = borrow_problem(inputs[2]);
        const CoppScpOptions options_scp = copy_scp_options(inputs, 3);
        const bool update_reference = copy_bool_scalar(inputs[7], "update_reference");
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 8);

        CoppScpResultGuard result;
        auto *solver = static_cast<CoppScpSolver *>(borrowed.ptr);
        const CoppStatus status = socp
                                      ? copp_scp_solver_topp3_socp(
                                            solver, rows.instance, rows.constraints, options, options_scp,
                                            update_reference ? 1 : 0, &result.value)
                                      : copp_scp_solver_topp3_lp(
                                            solver, rows.instance, rows.constraints, options, options_scp,
                                            update_reference ? 1 : 0, &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = scp_result_output(result.value);
    }

    void scp_solver_copp3_socp(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 16 + kClarabelOptionsArgCount, "scp_solver_copp3_socp");
        require_output_count_at_least(outputs, 1, "scp_solver_copp3_socp");
        require_output_count_at_most(outputs, 1, "scp_solver_copp3_socp");

        const auto id = copy_handle_id(inputs[1], "solver_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::ScpSolver);
        const auto rows = borrow_problem(inputs[2]);
        const CoppScpOptions options_scp = copy_scp_options(inputs, 3);
        const bool update_reference = copy_bool_scalar(inputs[7], "update_reference");
        const ObjectiveStorage objectives = copy_optional_objectives(inputs, 8);
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 16);

        CoppScpResultGuard result;
        const CoppStatus status = copp_scp_solver_copp3_socp(
            static_cast<CoppScpSolver *>(borrowed.ptr),
            rows.instance,
            rows.constraints,
            objective_data(objectives),
            objectives.objectives.size(),
            options,
            options_scp,
            update_reference ? 1 : 0,
            &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = scp_result_output(result.value);
    }

    void scp_solver_a_ref(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "scp_solver_a_ref");
        require_output_count_at_least(outputs, 2, "scp_solver_a_ref");
        require_output_count_at_most(outputs, 2, "scp_solver_a_ref");

        const auto id = copy_handle_id(inputs[1], "solver_id");
        auto borrowed = borrow_const_handle(id, HandleKind::ScpSolver, true);
        bool present = false;
        CoppVecGuard a_ref;
        const CoppStatus status = copp_scp_solver_a_ref(
            static_cast<const CoppScpSolver *>(borrowed.ptr), &present, &a_ref.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(present);
        outputs[1] = column_vector_output(a_ref.value);
    }

    void scp_solver_result(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "scp_solver_result");
        require_output_count_at_least(outputs, 2, "scp_solver_result");
        require_output_count_at_most(outputs, 2, "scp_solver_result");

        const auto id = copy_handle_id(inputs[1], "solver_id");
        auto borrowed = borrow_const_handle(id, HandleKind::ScpSolver, true);
        bool present = false;
        CoppScpResultGuard result;
        const CoppStatus status = copp_scp_solver_result(
            static_cast<const CoppScpSolver *>(borrowed.ptr), &present, &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(present);
        outputs[1] = present ? scp_result_output(result.value) : factory_.createArray<double>({0, 0});
    }
