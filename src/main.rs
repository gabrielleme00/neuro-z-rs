mod neuralnet;
mod utils;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use neuralnet::*;
use utils::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = "models/mnist.json";

    let ((train_features, train_labels), (test_features, test_labels)) = load_datasets()?;
    let train_labels = one_hot_encode(train_labels);
    let test_labels = one_hot_encode(test_labels);

    let mut nn = load_or_generate_model(model_path, &[28 * 28, 16, 16, 10]);

    nn.train(&train_features, &train_labels, 1);
    evaluate_model(&nn, test_features.view(), test_labels.view());

    save_model(&nn, model_path);

    Ok(())
}

fn load_datasets(
) -> Result<((Array2<f64>, Array1<u8>), (Array2<f64>, Array1<u8>)), Box<dyn std::error::Error>> {
    let train_dataset_path = "datasets/mnist_train.csv";
    let test_dataset_path = "datasets/mnist_test.csv";

    println!("Loading train dataset... ({})", train_dataset_path);
    let (train_features, train_labels) = load_csv_dataset(train_dataset_path, true)?;

    println!("Loading test dataset... ({})", test_dataset_path);
    let (test_features, test_labels) = load_csv_dataset(test_dataset_path, true)?;

    println!("Datasets loaded.");
    Ok(((train_features, train_labels), (test_features, test_labels)))
}

fn one_hot_encode(labels: Array1<u8>) -> Array2<f64> {
    let num_classes = 10;

    let mut labels_one_hot = Array2::<f64>::zeros((labels.len(), num_classes));
    for (i, &label) in labels.iter().enumerate() {
        labels_one_hot[(i, label as usize)] = 1.0;
    }

    labels_one_hot
}

/// Load or generate a new neural network model.
fn load_or_generate_model(path: &str, sizes: &[usize]) -> NeuralNetwork {
    use crate::neuralnet::activation::Activation;

    match NeuralNetwork::load(path) {
        Ok(result) => {
            println!("Found '{}', using it...", path);
            result
        }
        Err(_) => {
            println!("Could not find '{}', Generating new model...", path);
            NeuralNetworkBuilder::new(sizes)
                .with_output_layer_activation(Activation::Softmax)
                .with_hidden_layer_activation(Activation::Relu)
                .build()
        }
    }
}

/// Retrieve the training data.
// fn get_training_data() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
//     let inputs = vec![
//         vec![0.0, 0.0],
//         vec![0.0, 1.0],
//         vec![1.0, 0.0],
//         vec![1.0, 1.0],
//     ];
//     let targets = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];
//     (inputs, targets)
// }

fn get_index_of_max(arr: ArrayView1<f64>) -> usize {
    arr
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(index, _)| index)
        .unwrap()
}

/// Evaluate the neural network model on the dataset.
fn evaluate_model(
    nn: &NeuralNetwork,
    features: ArrayView2<f64>,
    labels: ArrayView2<f64>,
) {
    println!("--- # RESULTS # ---");

    let correct = features
        .axis_iter(Axis(0))
        .zip(labels.axis_iter(Axis(0)))
        .filter(|(input, target)| {
            let output = nn.forward(input.to_owned());
            let predicted = get_index_of_max(output.view());
            let actual = get_index_of_max(target.view());
            predicted == actual
        })
        .count();

    println!(
        "Test Accuracy: {:.2}%",
        (correct as f64 / features.len_of(Axis(0)) as f64) * 100.0
    );
}

/// Get the verdict of the model's output compared to the target.
// fn get_verdict(output: &[f64], target: &[f64], tolerance_margin: f64) -> &'static str {
//     let difference = (output[0] - target[0]).abs();
//     if difference <= tolerance_margin {
//         "GOOD"
//     } else {
//         "BAD"
//     }
// }

/// Save the neural network model.
fn save_model(nn: &NeuralNetwork, path: &str) {
    print!("Saving model to '{}'... ", path);
    match nn.save(path) {
        Ok(_) => println!("Success!"),
        Err(err) => eprintln!("Error saving model: {}", err),
    }
}
