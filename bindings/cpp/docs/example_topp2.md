\page cpp_example_topp2 RA - Speed Planning and Uniform Sampling

A three-axis machine follows a Lissajous curve from rest to rest. The program plans the motion with @ref cpp_topp2_ra "TOPP2-RA" and samples the path parameter at the control period.

# TOPP2-RA - Three-Axis Motion and Uniform Sampling {#cpp_example_ra2}

`topp2_ra.cpp` supplies analytic expressions for the three axis positions and their first and second path derivatives. The axes have different frequencies and phases. The axis limiting the feed can change along the path.

<details>
<summary>Full example · topp2_ra.cpp</summary>

@anchor cpp_src_topp2_ra
@include topp2_ra.cpp

</details>

## Define the Path and Apply Axis Limits

The callback fills the position matrix `q` and the path derivative matrices `dq` and `ddq`, one column per station. Axis @f$i@f$ has position @f$q_i(s)=\sin(\omega_i s+\varphi_i)@f$.

@dontinclude topp2_ra.cpp
@skip auto path = copp::Path::from_evaluator_2nd
@until });

Choose @f$N=1001@f$ equally spaced stations on @f$s\in[0,1]@f$ and set each axis velocity and acceleration range to @f$[-1,1]@f$. Call @ref copp::Robot::track "Robot::track" to create a path instance and @ref copp::PathInstance::generate_constraints "generate_constraints" to generate the constraints.

@skip const std::vector<double> upper
@until instance.generate_constraints

## Solve and Sample at the Control Period

The interval includes both endpoints. The two zeros in @ref copp::Boundary2 "Boundary2" specify the squared parameter speeds at the start and end. Keep the path instance and constraints alive through the solve.

@skip namespace topp2 =
@until t_to_s_topp2_uniform

The stations are evenly spaced in path parameter. Travel time between successive stations varies with speed. The array `a` stores squared parameter speed at each station, so `a.size()` is 1001. The call to @ref copp::interpolation::s_to_t_topp2 "s_to_t_topp2" uses these values to compute station arrival times.

The controller samples in time. Starting at the initial time, @ref copp::interpolation::t_to_s_topp2_uniform "t_to_s_topp2_uniform" finds the path parameter every 1 ms and stores the results in `s_t`. The value of `s_t.size()` depends on traversal time, the sampling period and @ref cpp_interpolation "endpoint sampling".

## Compute Axis Velocities from the Profile {#cpp_example_topp2_result}

Call @ref copp::PathInstance::eval "PathInstance::eval" in the configuration space with the station grid used in the solve. The returned `dq(i, k)` is the path derivative at station @f$k@f$ for axis @f$i@f$. Multiply it by the parameter speed at that station to get the axis velocity @f$\dot q_i(t_k)=q_i'(s_k)\sqrt{a_k}@f$.

For axis positions at the control instants, evaluate configuration space on `s_t`. Each output column now refers to a time sample. Its index cannot be used directly to look up the station array `a`.

