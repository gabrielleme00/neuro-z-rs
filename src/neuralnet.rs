pub(crate) mod activation;
mod layer;
mod loss;

use activation::*;
use layer::*;
use loss::*;
use ndarray::{Array1, Array2, Axis};
use serde::{Deserialize, Serialize};
use serde_json;
use std::time::Instant;

#[derive(Serialize, Deserialize)]
pub struct NeuralNetwork {
    layers: Vec<Layer>,
}

pub struct NeuralNetworkBuilder {
    sizes: Vec<usize>,
    output_layer_activation: Activation,
    hidden_layer_activation: Activation,
}

impl NeuralNetwork {
    pub fn forward(&self, mut input: Array1<f64>) -> Array1<f64> {
        for layer in &self.layers {
            input = layer.forward(&input.view());
        }
        input
    }

    pub fn train(&mut self, features: &Array2<f64>, labels: &Array2<f64>, epochs: usize) -> f64 {
        let loss_function = LossFunction::CrossEntropy;

        let mut last_epoch_loss = f64::INFINITY;
        let mut low_improvement_epochs = 0;
        let loss_tolerance = 1e-6;
        let max_low_improvement_epochs = 100;

        let initial_learning_rate: f64 = 0.1;
        let decay_rate = 0.001;

        let mut start_of_epoch = Instant::now();
        for epoch in 0..epochs {
            let mut epoch_loss = 0.0;
            let learning_rate = initial_learning_rate / (1.0 + decay_rate * epoch as f64);
            let total_samples = features.len_of(Axis(0));

            // Iterate through each sample
            let mut start_of_sample_batch = Instant::now();
            for i in 0..total_samples {
                if i % 10_000 == 0 {
                    let time_taken = start_of_sample_batch.elapsed();
                    start_of_sample_batch = Instant::now();
                    println!("{i}/{total_samples} ({:.2?})", time_taken);
                }

                let input = features.row(i);
                let target = labels.row(i);

                // Forward pass
                let mut activations = vec![input.to_owned()];
                for layer in &self.layers {
                    activations.push(layer.forward(&activations.last().unwrap().view()));
                }

                // Compute loss
                let predicted = activations.last().unwrap();
                let sample_loss = loss_function.compute(&predicted.view(), &target);
                epoch_loss += sample_loss;

                // Compute error (difference between predicted and target)
                let mut error = predicted
                    .iter()
                    .zip(target)
                    .map(|(p, t)| p - t)
                    .collect::<Array1<f64>>();

                // Backward pass (backpropagation)
                for (i, layer) in self.layers.iter_mut().enumerate().rev() {
                    let input = &activations[i];
                    let output = &activations[i + 1];

                    // Gradient calculation
                    let delta = &error * &layer.activation.compute_derivative(output);
                    let delta_col = delta.clone().insert_axis(Axis(1));
                    let input_row = input.clone().insert_axis(Axis(0));
                    let gradient = delta_col.dot(&input_row);

                    // Update weights and biases
                    layer.weights -= &(&gradient * learning_rate);
                    layer.biases -= &(&delta * learning_rate);

                    // Propagate the error to the previous layer
                    error = layer.weights.t().dot(&delta);
                }
            }

            let average_loss = epoch_loss / features.len() as f64;

            // Prevent overfitting or wasted computation
            if (last_epoch_loss - average_loss).abs() < loss_tolerance {
                low_improvement_epochs += 1;
                if low_improvement_epochs >= max_low_improvement_epochs {
                    println!(
                        "Early stopping at epoch {}: Loss = {:.8}",
                        epoch + 1,
                        average_loss
                    );
                    break;
                } else {
                    low_improvement_epochs = 0;
                }
            }
            last_epoch_loss = average_loss;

            // Print epoch info
            let time_taken = start_of_epoch.elapsed();
            start_of_epoch = Instant::now();
            println!(
                "End of epoch {}: Loss = {:.8} ({:.2?})",
                epoch + 1,
                average_loss,
                time_taken
            );
        }

        last_epoch_loss
    }

    pub fn save(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let json = serde_json::to_string(self)?;
        Ok(std::fs::write(path, json)?)
    }

    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str::<Self>(&json)?)
    }
}

impl NeuralNetworkBuilder {
    /// Takes the number of neurons in each layer to create a NeuralNetwork.
    pub fn new(sizes: &[usize]) -> Self {
        Self {
            sizes: sizes.to_vec(),
            output_layer_activation: Activation::Sigmoid,
            hidden_layer_activation: Activation::Relu,
        }
    }

    pub fn with_hidden_layer_activation(
        mut self,
        activation: Activation,
    ) -> Self {
        self.hidden_layer_activation = activation;
        self
    }

    pub fn with_output_layer_activation(
        mut self,
        activation: Activation,
    ) -> Self {
        self.output_layer_activation = activation;
        self
    }

    pub fn build(self) -> NeuralNetwork {
        use Activation::*;

        let layers = self
            .sizes
            .windows(2)
            .enumerate()
            .map(|(i, pair)| {
                let (input_size, output_size) = (pair[0], pair[1]);
                let is_output = i == self.sizes.len() - 2;
                if is_output {
                    Layer::new(input_size, output_size, Sigmoid)
                } else {
                    Layer::new(input_size, output_size, Relu)
                }
            })
            .collect();

        NeuralNetwork { layers }
    }
}
