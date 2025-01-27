use ndarray::{Array1, Array2};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};

/// A function to load a CSV dataset.
/// The first column is assumed to be the label, and the rest are features.
pub fn load_csv_dataset(
    file_path: &str,
    normalize: bool,
) -> Result<(Array2<f64>, Array1<u8>), Box<dyn Error>> {
    // File reader
    let file = File::open(file_path)?;
    let reader = BufReader::new(file);

    // Vecs to store extracted features and labels
    let mut features = Vec::new();
    let mut labels = Vec::new();

    // Count feature rows and columns to create ndarray's Array2
    let mut feature_rows = 0;
    let mut features_cols = 0;

    // Read each line, skipping the first one (column labels)
    for (i, line) in reader.lines().skip(1).enumerate() {
        feature_rows += 1;

        // Extract all values from the line
        let line = line?;
        let values: Vec<f64> = line
            .split(',')
            .map(|v| {
                v.parse()
                    .unwrap_or_else(|e| panic!("Invalid number '{}' on line {}: {}", v, i + 1, e))
            })
            .collect();

        // First value is the label
        let line_label = values[0] as u8;
        labels.push(line_label);

        // Remaining values are the features
        let line_features = values[1..].to_vec();
        features_cols = line_features.len();
        features.extend_from_slice(&line_features);
    }

    // Update native Vecs to ndarray arrays
    let features = Array2::from_shape_vec((feature_rows, features_cols), features)?;
    let labels = Array1::from_shape_vec(labels.len(), labels)?;

    // Normalize feature values
    if normalize {
        let normalize_pixel = |p: &f64| *p / 255.0;
        features.map(normalize_pixel);
    }

    Ok((features, labels))
}

pub mod ndarray_serde {
    use ndarray::{Array1, Array2};
    use serde::{Deserialize, Serialize};

    /// Helper functions for serializing and deserializing `Array1<f64>`.
    pub fn serialize_array1<S>(array: &Array1<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let vec: Vec<f64> = array.to_vec();
        vec.serialize(serializer)
    }

    pub fn deserialize_array1<'de, D>(deserializer: D) -> Result<Array1<f64>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let vec: Vec<f64> = Vec::deserialize(deserializer)?;
        Ok(Array1::from(vec))
    }

    /// Helper functions for serializing and deserializing `Array2<f64>`.
    pub fn serialize_array2<S>(array: &Array2<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let vec: Vec<Vec<f64>> = array.outer_iter().map(|row| row.to_vec()).collect();
        vec.serialize(serializer)
    }

    pub fn deserialize_array2<'de, D>(deserializer: D) -> Result<Array2<f64>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let vec: Vec<Vec<f64>> = Vec::deserialize(deserializer)?;
        let rows = vec.len();
        let cols = vec.get(0).map_or(0, |row| row.len());
        let flat: Vec<f64> = vec.into_iter().flatten().collect();
        Array2::from_shape_vec((rows, cols), flat).map_err(serde::de::Error::custom)
    }
}
