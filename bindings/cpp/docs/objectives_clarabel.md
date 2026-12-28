\page cpp_objectives_clarabel Objectives

`<copp/objective.hpp>`

To set up a COPP problem, choose one or more objectives and specify a finite, nonnegative `weight` for each one. Pass the list to `Problem`. The additional inputs depend on the objective.

| Objective | C++ method | Additional inputs |
|---|---|---|
| Traversal time | @ref copp::Objective::Time "Time" | None |
| Thermal energy | @ref copp::Objective::ThermalEnergy "ThermalEnergy" | Normalization vector `normalize` |
| Linear objective | @ref copp::Objective::Linear "Linear" | Coefficient vectors `alpha` and `beta` |
| Total variation of torque | @ref copp::Objective::TotalVariationTorque "TotalVariationTorque" | Normalization vector `normalize` |


Use @ref copp::TorqueLimits "TorqueLimits" to specify upper and lower @ref cpp_robot_constraints "torque limits" separately.

# Building an Objective List

This two-axis example uses [`copp::objective`](@ref copp::objective) to set the time weight to 1.0 and the thermal energy weight to 0.1. The second argument of `ThermalEnergy` supplies one normalization factor per axis.

```cpp
std::vector<copp::Objective> objectives{
    copp::objective::Time(1.0),
    copp::objective::ThermalEnergy(0.1, {1.0, 1.0}),
};
```

[`copp::Objective`](@ref copp::Objective) copies the coefficient vectors. The `Problem` constructor checks their lengths against the number of torque components and the planning range.

# Objectives Supported by Each Solver

| Objective | COPP2-SOCP | COPP3-SOCP |
|---|:---:|:---:|
| `Time` | yes | yes |
| `ThermalEnergy` | yes | yes |
| `Linear` | yes | yes |
| `TotalVariationTorque` | yes | yes |

# Vector Lengths and Torque Coefficients

<b>Thermal energy and total variation of torque</b> Supply one finite, nonnegative entry in `normalize` for each torque component, in the same order.

<b>Linear objective</b> For `Linear`, supply `alpha` for squared parameter speeds `a` and `beta` for parameter accelerations `b`. Entries in both vectors must be finite and may be negative.

The station count `s_len` includes both endpoints. The length of `beta` depends on the @ref cpp_order_profiles "discretization of parameter acceleration".

| Model | Length of `alpha` | Length of `beta` |
|---|---|---|
| COPP2 | `alpha.size() == s_len` | `beta.size() == s_len - 1` |
| COPP3 | `alpha.size() == s_len` | `beta.size() == s_len` |

The [local indices](@ref cpp_station_ranges) of `alpha` and `beta` match those of `a` and `b`, respectively.

<b>Torque inputs</b> Thermal energy and total variation of torque require a path instance with a dynamics model or explicit torque coefficients for each station.

For a single solve, coefficients supplied through [`ProblemInput::with_torque_coefficients`](@ref copp::ProblemInput::with_torque_coefficients) take precedence. They are required for torque objectives when the only input is `copp::Constraints`.

For thermal energy or torque variation in @ref cpp_solvers_scp "full-path SCP", provide a path instance with a dynamics model. `scp::Solver` computes torque coefficients from that model and rejects explicit coefficients at construction.

For solvers that use Clarabel, see @ref cpp_clarabel to adjust settings and read diagnostics.

# Related Examples

- @ref cpp_example_socp2 "Time and thermal energy with COPP2-SOCP"
- @ref cpp_example_socp_energy "Thermal energy with COPP3-SOCP"
