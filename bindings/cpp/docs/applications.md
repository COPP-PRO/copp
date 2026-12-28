\page cpp_applications Application Examples

The examples are grouped by planning task. Each uses a complete C++ program to explain the constraints, solver calls and output. For a particular algorithm, see @ref cpp_solver_examples "Examples by Solver".

# Whole-Path Planning

- @subpage cpp_example_topp2 — Plan three-axis motion with TOPP2-RA, interpolate at the control period and recover axis velocities from parameter speeds at the stations.
- @subpage cpp_example_lp — Plan three-axis motion with TOPP3-LP and distinguish its linear objective from the traversal time of the resulting motion.
- @subpage cpp_example_socp — Read traversal time and the combined objective for two axes with COPP2-SOCP. The three-axis examples minimize time with TOPP3-SOCP and a combination of time and thermal energy with COPP3-SOCP.

