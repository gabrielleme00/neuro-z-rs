use ndarray::ArrayView1;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub enum LossFunction {
    /// MSE - Best used for: Regression.
    MeanSquaredError,
    /// Cross Entroy - Best used for: Classification.
    CrossEntropy,
    /// Hinge Loss - Best used for: SVMs.
    Hinge,
    /// MAE - Best used for: Regression.
    MeanAbsoluteError,
    /// BCE - Best used for: Binary Classification.
    BinaryCrossEntropy,
}

impl LossFunction {
    pub fn compute(&self, predicted: &ArrayView1<f64>, target: &ArrayView1<f64>) -> f64 {
        match self {
            Self::MeanSquaredError => {
                predicted
                    .iter()
                    .zip(target)
                    .map(|(p, t)| (p - t).powi(2))
                    .sum::<f64>()
                    / predicted.len() as f64
            }
            Self::CrossEntropy => {
                predicted
                    .iter()
                    .zip(target)
                    .map(|(p , t)| {
                        // Avoid log(0) by clamping predicted values
                        let epsilon = 1e-12;
                        let p = p.clamp(epsilon, 1.0 - epsilon);
                        -t * p.ln() // -t * log(p)
                    })
                    .sum()
            },
            Self::Hinge => todo!(),
            Self::MeanAbsoluteError => todo!(),
            Self::BinaryCrossEntropy => todo!(),
        }
    }
}
