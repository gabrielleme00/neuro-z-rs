use crate::ndarray_serde::{
    deserialize_array1, deserialize_array2, serialize_array1, serialize_array2,
};
use crate::neuralnet::activation::Activation;
use ndarray::{Array1, Array2, ArrayView1};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct Layer {
    #[serde(
        serialize_with = "serialize_array2",
        deserialize_with = "deserialize_array2"
    )]
    pub weights: Array2<f64>,
    #[serde(
        serialize_with = "serialize_array1",
        deserialize_with = "deserialize_array1"
    )]
    pub biases: Array1<f64>,
    pub activation: Activation,
    pub activation_derivative: Activation,
}

impl Layer {
    pub fn new(
        input_size: usize,
        output_size: usize,
        activation: Activation,
        activation_derivative: Activation,
    ) -> Self {
        let mut rng = rand::thread_rng();

        let range = (6.0 / (input_size + output_size) as f64).sqrt();
        let weights =
            Array2::from_shape_fn((output_size, input_size), |_| rng.gen_range(-range..range));
        let biases = Array1::from_shape_fn(output_size, |_| rng.gen_range(-1.0..1.0));

        Self {
            weights,
            biases,
            activation,
            activation_derivative,
        }
    }

    pub fn forward(&self, input: &ArrayView1<f64>) -> Array1<f64> {
        let weighted_sum = self.weights.dot(input) + &self.biases;
        self.activation.compute(&weighted_sum)
    }
}
