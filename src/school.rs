use rand::RngExt;
use rand::seq::index;
use rand::Rng;
use core::error;
use std::fs;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

use crate::neural_network;
use crate::colosseum;
use crate::util::sigmoid_derivative;
use crate::{PATH_SOFT, PATH_BACK, PATH_DATA, DATA_PREFIX};

#[derive(Serialize, Deserialize, PartialEq, Clone)]
pub struct Data {
    input: Vec<f32>,
    wanted_output: Vec<f32>
}
impl Data {
    pub fn new(input: Vec<f32>, wanted_output: Vec<f32>) -> Self {
        Self { input, wanted_output }
    }
}

pub fn train_fittest_network(iteration: u32, mutation_rate: f32, fighters: u32) -> neural_network::Network {
    //let network = neural_network::Network::new(&[crate::COLS * crate::ROWS * 3, 42, 42, crate::COLS]);
    //network.save_to_file("best.json").expect("Failed to save network");
    let mut new_network = neural_network::Network::load_from_file(&format!("{}best.json", PATH_SOFT)).expect("Failed to load network from file");
    new_network.version += 1;
    new_network.save_to_file(&format!("{}soft_{}.json", PATH_SOFT, new_network.version)).expect("Failed to save network");

    let mut networks = Vec::new();
    for _ in 0..fighters {
        let mut network = new_network.clone();
        mutate(&mut network, mutation_rate);
        networks.push(network);
    }

    for i in 0..iteration {
        println!("Iteration: {}", i + 1);
        networks = simple_survival_of_the_fittest(networks, mutation_rate);
    }
    let best_network = &networks[0];
    best_network.save_to_file(&format!("{}best.json", PATH_SOFT)).expect("Failed to save network");
    return best_network.clone();
}

fn simple_survival_of_the_fittest(networks: Vec<neural_network::Network>, mutation_rate: f32) -> Vec<neural_network::Network> {
    let round = 3;
    let mut score = vec![0; networks.len()];
    for _ in 0..round {
        for i in 0..networks.len() {
            for j in 0..networks.len() {
                if i != j {
                    let (win1, win2) = colosseum::fight(&networks[i], &networks[j]);
                    if win1 {
                        score[i] += 1;
                    } else if win2 {
                        score[j] += 1;
                    }
                }
            }
        }
    }
    let mut networks_with_scores: Vec<(neural_network::Network, i32)> = networks.into_iter().zip(score.into_iter()).collect();
    networks_with_scores.sort_by(|a, b| b.1.cmp(&a.1));
    let networks: Vec<neural_network::Network> = networks_with_scores.into_iter().map(|(network, _)| network).collect();

    let survivors = networks.len() / 2;
    let mut new_generation = networks[..survivors].to_vec();
    for i in 0..survivors {
        let mut child = new_generation[i].clone();
        mutate(&mut child, mutation_rate);
        new_generation.push(child);
    }
    return new_generation;
}


pub fn mutate(network: &mut neural_network::Network, mutation_rate: f32) {
    for layer in &mut network.layers {
        for i in 0..layer.weights.len() {
            for j in 0..layer.weights[i].len() {
                let mutation_amount = rand::random::<f32>() * 2.0 * mutation_rate - mutation_rate;
                layer.weights[i][j] += mutation_amount;
            }
        }
        for i in 0..layer.biases.len() {
            let mutation_amount = rand::random::<f32>() * 2.0 * mutation_rate - mutation_rate;
            layer.biases[i] += mutation_amount;
        }
    }
}

pub fn get_random_data() -> std::io::Result<Data> {
    let mut rng = rand::rng();
    let data_count = crate::util::get_data_count(PATH_DATA);
    let index: usize = rng.random_range(0..data_count);
    let path = Path::new(PATH_DATA).join(format!("{}{}.json", DATA_PREFIX, index));
    let serialized = fs::read_to_string(path)?;
    let data: Data = serde_json::from_str(&serialized).unwrap();
    return Ok(data);
}
pub fn load_all_data() -> std::io::Result<Vec<Data>> {
    let mut data_set: Vec<Data> = Vec::new();
    let data_count = crate::util::get_data_count(PATH_DATA);
    for index in 0..data_count {
        let path = Path::new(PATH_DATA).join(format!("{}{}.json", DATA_PREFIX, index));
        let serialized = fs::read_to_string(path)?;
        let data: Data = serde_json::from_str(&serialized).expect("Failed to load Data");
        data_set.push(data);
    }
    return Ok(data_set);
}

pub fn train_with_data(iteration: u32, mutation_rate: f32) -> neural_network::Network {
    let now = Instant::now();
    let mut new_network = neural_network::Network::load_from_file(&format!("{}best.json", PATH_BACK)).expect("Failed to load network from file");
    new_network.version += 1;
    new_network.save_to_file(&format!("{}back_{}.json", PATH_BACK, new_network.version)).expect("Failed to save network");

    let data_set = load_all_data().expect("Failed to load dataset");
    let mut rng = rand::rng();

    for i in 0..iteration {
        let index = rng.random_range(0..data_set.len());
        let data = &data_set[index];
        let error_sum = crate::school::backpropagation(&mut new_network, &data, mutation_rate);
        if (i + 1) % 1000 == 0 {
            println!("Iteration: {}, with an error of: {}", i + 1, error_sum);
        }
    }

    let elapsed = now.elapsed();
    println!("Finished Training with {:?}", elapsed);

    let best_network = &new_network;
    best_network.save_to_file(&format!("{}best.json", PATH_BACK)).expect("Failed to save network");
    return best_network.clone();
}

pub fn backpropagation(network: &mut neural_network::Network, data: &Data, learning_rate: f32) -> f32 {
    let num_layers = network.layers.len();
    if num_layers == 0 {
        return 0.0;
    }

    let mut layer_outputs: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
    for (i, layer) in network.layers.iter().enumerate() {
        let input = if i == 0 {
            &data.input
        } else {
            &layer_outputs[i - 1]
        };
        layer_outputs.push(layer.forward(input));
    }

    let mut layer_errors: Vec<Vec<f32>> = vec![Vec::new(); num_layers];
    let mut error_sum: f32 = 0.0;
    for layer_index in (0..num_layers).rev() {
        let layer_output = &layer_outputs[layer_index];
        let mut errors = vec![0.0; layer_output.len()];

        if layer_index == num_layers - 1 {
            for i in 0..layer_output.len() {
                let err = data.wanted_output[i] - layer_output[i];
                errors[i] = err * crate::util::sigmoid_derivative(layer_output[i]);
                error_sum += errors[i].abs();
            }
        } else {
            let next_layer = &network.layers[layer_index + 1];
            let next_errors = &layer_errors[layer_index + 1];
            for i in 0..layer_output.len() {
                let mut sum = 0.0;
                for j in 0..next_layer.weights.len() {
                    sum += next_layer.weights[j][i] * next_errors[j];
                }
                errors[i] = sum * crate::util::sigmoid_derivative(layer_output[i]);
            }
        }

        layer_errors[layer_index] = errors;
    }

    for (layer_index, layer) in network.layers.iter_mut().enumerate() {
        let layer_error = &layer_errors[layer_index];
        let prev_output = if layer_index == 0 {
            &data.input
        } else {
            &layer_outputs[layer_index - 1]
        };

        for (i, bias) in layer.biases.iter_mut().enumerate() {
            *bias += learning_rate * layer_error[i];
        }
        for (i, weights) in layer.weights.iter_mut().enumerate() {
            let step = learning_rate * layer_error[i];
            for (j, weight) in weights.iter_mut().enumerate() {
                *weight += step * prev_output[j];
            }
        }
    }
    return error_sum;
}