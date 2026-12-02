use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Debug)]
pub enum Activation {
    Sigmoid,
    Relu,
    Softmax,
}

impl Activation {
    /// Compute the activation function for a vector of values using `ndarray`.
    pub fn compute(&self, inputs: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Sigmoid => inputs.mapv(|x| 1.0 / (1.0 + (-x).exp())),
            Self::Relu => inputs.mapv(|x| if x > 0.0 { x } else { 0.0 }),
            Self::Softmax => {
                let max_input = inputs.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                let exp_values = inputs.mapv(|x| (x - max_input).exp());
                let sum_exp = exp_values.sum();
                exp_values / sum_exp
            }
        }
    }

    /// Compute the derivative activation function for a vector of values using `ndarray`.
    pub fn compute_derivative(&self, inputs: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Sigmoid => inputs.mapv(|x| x * (1.0 - x)),
            Self::Relu => inputs.mapv(|x| if x > 0.0 { 1.0 } else { 0.0 }),
            Self::Softmax => Self::Sigmoid.compute_derivative(inputs),
        }
    }
}
