use std::{fs, path};

mod board;
mod neural_network;
mod util;
mod school;
mod colosseum;

const PATH_SOFT: &str = "soft/";
const PATH_BACK: &str = "backwards/";
const PATH_DATA: &str = "data/Trainingdata/";
const DATA_PREFIX: &str = "data_";

const COLS: usize = 7;
const ROWS: usize = 6;

//&[COLS * ROWS * 3, 42, 42, COLS]

//let new_network = neural_network::Network::new(&[COLS * ROWS * 2, 42, 42, COLS]);
//new_network.save_to_file(&format!("{}best.json", PATH_SOFT)).expect("Failed to save network");

//let mut new_network = neural_network::Network::new(&[COLS * ROWS * 2, 42, 42, COLS]);
//school::mutate(&mut new_network, 0.1);
//new_network.save_to_file(&format!("{}best.json", PATH_BACK)).expect("Failed to save network");

fn main() {
    //school::train_fittest_network(2000, 0.1, 10);

    school::train_with_data(20000000, 0.001);

    let board_e: u64 = 0b00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000000;
    let board_y: u64 = 0b00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000000;
    let board_e2: u64 = 0b00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000000;
    let board_y2: u64 = 0b00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000001;
    let input_layer = board::board_to_input_array(board_e, board_y);
    let input_layer2 = board::board_to_input_array(board_e2, board_y2);
    util::print_layer(&input_layer, COLS, ROWS, 0);
    util::print_layer(&input_layer2, COLS, ROWS, 0);
    let new_network = neural_network::Network::load_from_file(&format!("{}best.json", PATH_BACK)).expect("Failed to load network from file");
    let output = new_network.forward(&input_layer);
    let output2 = new_network.forward(&input_layer2);
    let wanted_output = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let wanted_output2 = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let data = school::Data::new(input_layer.to_vec(), wanted_output.clone());
    let data2 = school::Data::new(input_layer2.to_vec(), wanted_output2.clone());

    let path = path::Path::new(PATH_DATA).join(format!("{}0.json", DATA_PREFIX));
    let serialized = serde_json::to_string_pretty(&data).unwrap();
    fs::write(path, serialized).expect("Crazy");
    let path = path::Path::new(PATH_DATA).join(format!("{}1.json", DATA_PREFIX));
    let serialized = serde_json::to_string_pretty(&data2).unwrap();
    fs::write(path, serialized).expect("Crazy");

    println!("Output: {:?}", output);
    println!("Wanted: {:?}", wanted_output);
    println!("Output: {:?}", output2);
    println!("Wanted: {:?}", wanted_output2);
}