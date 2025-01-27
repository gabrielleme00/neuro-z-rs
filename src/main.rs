mod neuralnet;
mod utils;

use ndarray::{Array1, Array2, ArrayView2, Axis};
use neuralnet::*;
use utils::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = "models/mnist.json";

    let ((train_features, train_labels), (_test_features, test_labels)) = load_datasets()?;
    let (train_labels, _test_labels) = one_hot_encode(train_labels, test_labels);

    let mut nn = load_or_generate_model(model_path, &[28 * 28, 16, 16, 10]);

    nn.train(&train_features, &train_labels, 3);
    evaluate_model(&nn, train_features.view(), train_labels.view());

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

fn one_hot_encode(train_labels: Array1<u8>, test_labels: Array1<u8>) -> (Array2<f64>, Array2<f64>) {
    let num_classes = 10;

    let mut train_one_hot = Array2::<f64>::zeros((train_labels.len(), num_classes));
    for (i, &label) in train_labels.iter().enumerate() {
        train_one_hot[(i, label as usize)] = 1.0;
    }

    let mut test_one_hot = Array2::<f64>::zeros((test_labels.len(), num_classes));
    for (i, &label) in test_labels.iter().enumerate() {
        test_one_hot[(i, label as usize)] = 1.0;
    }

    (train_one_hot, test_one_hot)
}

/// Load or generate a new neural network model.
fn load_or_generate_model(path: &str, sizes: &[usize]) -> NeuralNetwork {
    match NeuralNetwork::load(path) {
        Ok(result) => {
            println!("Found '{}', using it...", path);
            result
        }
        Err(_) => {
            println!("Could not find '{}', Generating new model...", path);
            NeuralNetwork::new(sizes)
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

/// Evaluate the neural network model on the dataset.
fn evaluate_model(nn: &NeuralNetwork, test_features: ArrayView2<f64>, test_labels: ArrayView2<f64>) {
    println!("--- # RESULTS # ---");

    let correct = test_features
        .axis_iter(Axis(0))
        .zip(test_labels.axis_iter(Axis(0)))
        .filter(|(input, target)| {
            let input_vec = input.to_owned();
            let output = nn.forward(input_vec);
            let predicted = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            let actual = target
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            predicted == actual
        })
        .count();

    println!(
        "Test Accuracy: {:.2}%",
        (correct as f64 / test_features.len_of(Axis(0)) as f64) * 100.0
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
