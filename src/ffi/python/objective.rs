//! Python wrappers for COPP objective descriptors.
//!
//! Python objective objects own all array data. Solver wrappers convert them
//! into borrowed [`CoppObjective`](crate::copp::CoppObjective) values only for
//! the duration of one Rust solver call.

use crate::copp::CoppObjective;
use crate::ffi::python::array::array_like_to_vec_f64 as array_like_to_vec;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyTuple};

/// Register objective-related classes on the native [`PyModule`].
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTimeObjective>()?;
    m.add_class::<PyLinearObjective>()?;
    m.add_class::<PyThermalEnergyObjective>()?;
    m.add_class::<PyTotalVariationTorqueObjective>()?;
    m.add_wrapped(pyo3::wrap_pymodule!(objective_doc))?;
    Ok(())
}

// The docstring of the Python module `copp_py.objective`, which takes it
// from `_native._doc_objective`: written here, next to its classes, it has a
// Chinese translation like every other docstring. A submodule exports no
// initialization symbol of its own.
/// Objective constructors for COPP solvers.
///
/// Use as ``copp.objective.Time(...)`` after ``import copp_py as copp``.
///
/// TOPP solvers minimize traversal time directly. COPP solvers accept one
/// objective or a list of objective descriptors and optimize their weighted sum.
/// The built-in descriptors are:
///
/// - ``Time(weight)`` for traversal-time cost.
/// - ``ThermalEnergy(weight, normalize)`` for torque-energy style cost.
/// - ``TotalVariationTorque(weight, normalize)`` for torque variation.
/// - ``Linear(weight, alpha, beta)`` for direct coefficients on profile variables.
///
/// For second-order COPP, ``alpha`` is node-based and ``beta`` is interval-based.
/// For third-order COPP, both arrays are node-based. Solver-side validation checks
/// the active length contract.
#[pymodule(submodule, name = "_doc_objective")]
mod objective_doc {}

/// Python-owned objective descriptor used internally by COPP solver wrappers.
#[derive(Clone)]
pub(crate) enum OwnedObjective {
    /// Time objective.
    Time {
        /// Objective weight.
        weight: f64,
    },
    /// Linear objective over second- or third-order profile variables.
    Linear {
        /// Objective weight.
        weight: f64,
        /// Node-based coefficient for `a`.
        alpha: Vec<f64>,
        /// Interval- or node-based coefficient for `b`.
        beta: Vec<f64>,
    },
    /// Thermal-energy objective.
    ThermalEnergy {
        /// Objective weight.
        weight: f64,
        /// Per-axis torque normalization.
        normalize: Vec<f64>,
    },
    /// Total-variation torque objective.
    TotalVariationTorque {
        /// Objective weight.
        weight: f64,
        /// Per-axis torque normalization.
        normalize: Vec<f64>,
    },
}

impl OwnedObjective {
    /// Borrow this owned descriptor as a Rust [`CoppObjective`].
    pub(crate) fn as_rust(&self) -> CoppObjective<'_> {
        match self {
            Self::Time { weight } => CoppObjective::Time(*weight),
            Self::Linear {
                weight,
                alpha,
                beta,
            } => CoppObjective::Linear(*weight, alpha.as_slice(), beta.as_slice()),
            Self::ThermalEnergy { weight, normalize } => {
                CoppObjective::ThermalEnergy(*weight, normalize.as_slice())
            }
            Self::TotalVariationTorque { weight, normalize } => {
                CoppObjective::TotalVariationTorque(*weight, normalize.as_slice())
            }
        }
    }

    /// A new Python objective object with the same data.
    fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match self.clone() {
            Self::Time { weight } => Py::new(py, PyTimeObjective { weight })?.into_any(),
            Self::Linear {
                weight,
                alpha,
                beta,
            } => Py::new(
                py,
                PyLinearObjective {
                    weight,
                    alpha,
                    beta,
                },
            )?
            .into_any(),
            Self::ThermalEnergy { weight, normalize } => {
                Py::new(py, PyThermalEnergyObjective { weight, normalize })?.into_any()
            }
            Self::TotalVariationTorque { weight, normalize } => {
                Py::new(py, PyTotalVariationTorqueObjective { weight, normalize })?.into_any()
            }
        })
    }
}

/// The objectives of a problem as a tuple of new Python objective objects.
pub(crate) fn objectives_to_tuple<'py>(
    py: Python<'py>,
    objectives: &[OwnedObjective],
) -> PyResult<Bound<'py, PyTuple>> {
    let items = objectives
        .iter()
        .map(|objective| objective.to_python(py))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// Time objective ``weight * integral(dt)``, the traversal time.
///
/// Parameters
/// ----------
/// weight : float
///     Weight of the objective in the weighted sum.
#[pyclass(name = "Time", module = "copp_py._native")]
pub(crate) struct PyTimeObjective {
    /// Objective weight.
    weight: f64,
}

#[pymethods]
impl PyTimeObjective {
    /// Construct a time objective.
    #[new]
    #[pyo3(signature = (weight = 1.0), text_signature = "(weight=1.0)")]
    fn new(weight: f64) -> Self {
        Self { weight }
    }

    /// Return the objective weight.
    #[getter]
    fn weight(&self) -> f64 {
        self.weight
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!("Time(weight={})", self.weight)
    }
}

/// Linear objective over profile variables.
///
/// In COPP2, ``alpha`` is node-based with length ``s_len``, while ``beta`` is
/// interval-based with length ``s_len - 1``. In COPP3, both arrays are
/// node-based with length ``s_len``. The solver checks the lengths.
///
/// Parameters
/// ----------
/// weight : float
///     Weight of the objective in the weighted sum.
/// alpha : ArrayLike
///     Coefficients of ``a``.
/// beta : ArrayLike
///     Coefficients of ``b``.
#[pyclass(name = "Linear", module = "copp_py._native")]
pub(crate) struct PyLinearObjective {
    /// Objective weight.
    weight: f64,
    /// Node-based coefficient for `a`.
    alpha: Vec<f64>,
    /// Interval- or node-based coefficient for `b`.
    beta: Vec<f64>,
}

#[pymethods]
impl PyLinearObjective {
    /// Construct a linear objective.
    #[new]
    #[pyo3(signature = (weight, alpha, beta), text_signature = "(weight, alpha, beta)")]
    fn new(weight: f64, alpha: &Bound<'_, PyAny>, beta: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            weight,
            alpha: array_like_to_vec("alpha", alpha)?,
            beta: array_like_to_vec("beta", beta)?,
        })
    }

    /// Return the objective weight.
    #[getter]
    fn weight(&self) -> f64 {
        self.weight
    }

    /// Return the coefficients of ``a``.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.alpha.clone())
    }

    /// Return the coefficients of ``b``.
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.beta.clone())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "Linear(weight={}, alpha_len={}, beta_len={})",
            self.weight,
            self.alpha.len(),
            self.beta.len()
        )
    }
}

/// Thermal-energy objective of the joint torques.
///
/// The torques come from the inverse dynamics of the robot, so build the
/// problem on a path instance whose robot has inverse dynamics, or pass
/// ``torque_coefficients``. Each torque is multiplied by its entry of
/// ``normalize`` before squaring.
///
/// Parameters
/// ----------
/// weight : float
///     Weight of the objective in the weighted sum.
/// normalize : ArrayLike
///     Per-axis torque normalization with length ``robot.dim``.
#[pyclass(name = "ThermalEnergy", module = "copp_py._native")]
pub(crate) struct PyThermalEnergyObjective {
    /// Objective weight.
    weight: f64,
    /// Per-axis torque normalization.
    normalize: Vec<f64>,
}

#[pymethods]
impl PyThermalEnergyObjective {
    /// Construct a thermal-energy objective.
    #[new]
    #[pyo3(signature = (weight, normalize), text_signature = "(weight, normalize)")]
    fn new(weight: f64, normalize: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            weight,
            normalize: array_like_to_vec("normalize", normalize)?,
        })
    }

    /// Return the objective weight.
    #[getter]
    fn weight(&self) -> f64 {
        self.weight
    }

    /// Return the per-axis torque normalization, of length ``robot.dim``.
    #[getter]
    fn normalize<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.normalize.clone())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "ThermalEnergy(weight={}, normalize_len={})",
            self.weight,
            self.normalize.len()
        )
    }
}

/// Total-variation torque objective.
///
/// The sum over the axes and the stations of the absolute torque change
/// between neighboring stations, each multiplied by its entry of
/// ``normalize``. COPP2-SOCP and COPP3-SOCP minimize it exactly. Solvers that
/// approximate it or do not support it say so in their own documentation.
///
/// Parameters
/// ----------
/// weight : float
///     Weight of the objective in the weighted sum.
/// normalize : ArrayLike
///     Per-axis torque normalization with length ``robot.dim``.
#[pyclass(name = "TotalVariationTorque", module = "copp_py._native")]
pub(crate) struct PyTotalVariationTorqueObjective {
    /// Objective weight.
    weight: f64,
    /// Per-axis torque normalization.
    normalize: Vec<f64>,
}

#[pymethods]
impl PyTotalVariationTorqueObjective {
    /// Construct a total-variation torque objective.
    #[new]
    #[pyo3(signature = (weight, normalize), text_signature = "(weight, normalize)")]
    fn new(weight: f64, normalize: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            weight,
            normalize: array_like_to_vec("normalize", normalize)?,
        })
    }

    /// Return the objective weight.
    #[getter]
    fn weight(&self) -> f64 {
        self.weight
    }

    /// Return the per-axis torque normalization, of length ``robot.dim``.
    #[getter]
    fn normalize<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.normalize.clone())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "TotalVariationTorque(weight={}, normalize_len={})",
            self.weight,
            self.normalize.len()
        )
    }
}

/// Parse one objective or an iterable of objectives.
pub(crate) fn parse_objectives(objectives: &Bound<'_, PyAny>) -> PyResult<Vec<OwnedObjective>> {
    if let Some(objective) = parse_objective_item(objectives)? {
        return Ok(vec![objective]);
    }

    let iter = objectives.try_iter().map_err(|_| {
        PyValueError::new_err(
            "`objectives` must be an objective object, an objective dict, or an iterable of them",
        )
    })?;
    let mut parsed = Vec::new();
    for item in iter {
        let item = item?;
        let objective = parse_objective_item(&item)?.ok_or_else(|| {
            PyValueError::new_err(
                "each objective must be Time, Linear, ThermalEnergy, TotalVariationTorque, or a dict",
            )
        })?;
        parsed.push(objective);
    }
    Ok(parsed)
}

/// Parse a single objective item.
fn parse_objective_item(obj: &Bound<'_, PyAny>) -> PyResult<Option<OwnedObjective>> {
    if let Ok(value) = obj.extract::<PyRef<'_, PyTimeObjective>>() {
        return Ok(Some(OwnedObjective::Time {
            weight: value.weight,
        }));
    }
    if let Ok(value) = obj.extract::<PyRef<'_, PyLinearObjective>>() {
        return Ok(Some(OwnedObjective::Linear {
            weight: value.weight,
            alpha: value.alpha.clone(),
            beta: value.beta.clone(),
        }));
    }
    if let Ok(value) = obj.extract::<PyRef<'_, PyThermalEnergyObjective>>() {
        return Ok(Some(OwnedObjective::ThermalEnergy {
            weight: value.weight,
            normalize: value.normalize.clone(),
        }));
    }
    if let Ok(value) = obj.extract::<PyRef<'_, PyTotalVariationTorqueObjective>>() {
        return Ok(Some(OwnedObjective::TotalVariationTorque {
            weight: value.weight,
            normalize: value.normalize.clone(),
        }));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        return parse_objective_dict(dict).map(Some);
    }
    Ok(None)
}

/// Parse a dict objective descriptor.
fn parse_objective_dict(dict: &Bound<'_, PyDict>) -> PyResult<OwnedObjective> {
    let kind = required_item(dict, "kind")?;
    let kind = normalize_token(
        kind.extract::<&str>()
            .map_err(|_| PyValueError::new_err("objective dict field `kind` must be a string"))?,
    );
    let weight = required_item(dict, "weight")?
        .extract::<f64>()
        .map_err(|_| PyValueError::new_err("objective dict field `weight` must be a float"))?;

    match kind.as_str() {
        "time" => Ok(OwnedObjective::Time { weight }),
        "linear" => Ok(OwnedObjective::Linear {
            weight,
            alpha: array_like_to_vec("alpha", &required_item(dict, "alpha")?)?,
            beta: array_like_to_vec("beta", &required_item(dict, "beta")?)?,
        }),
        "thermal_energy" | "thermalenergy" | "thermal" => Ok(OwnedObjective::ThermalEnergy {
            weight,
            normalize: array_like_to_vec("normalize", &required_item(dict, "normalize")?)?,
        }),
        "total_variation_torque" | "totalvariationtorque" | "tv_torque" | "tvtorque" => {
            Ok(OwnedObjective::TotalVariationTorque {
                weight,
                normalize: array_like_to_vec("normalize", &required_item(dict, "normalize")?)?,
            })
        }
        _ => Err(PyValueError::new_err(
            "objective dict field `kind` must be one of \"time\", \"linear\", \"thermal_energy\", or \"total_variation_torque\"",
        )),
    }
}

/// Return a required dict item.
fn required_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?.ok_or_else(|| {
        PyValueError::new_err(format!("objective dict is missing required field `{key}`"))
    })
}

/// Normalize user-facing objective kind strings for lenient matching.
fn normalize_token(text: &str) -> String {
    text.trim().to_ascii_lowercase().replace('-', "_")
}
