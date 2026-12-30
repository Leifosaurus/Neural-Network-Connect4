use crate::{COLS, ROWS};

pub fn board_to_input_array(board_e: u64, board_y: u64) -> [f32; 2 * ROWS * COLS] {
    let mut out = [0.0; 2 * ROWS * COLS];
    let boards = [board_e, board_y];

    for (ch, board) in boards.into_iter().enumerate() {
        let base = ch * ROWS * COLS;
        for row in 0..ROWS {
            for col in 0..COLS {
                let bit_index = row * (COLS + 1) + col;
                out[base + row * COLS + col] = ((board >> bit_index) & 1) as f32;
            }
        }
    }
    return out;
}

pub fn check_winner(board: u64) -> bool {
    let directions = [1, 8, 7, 9];
    for &direction in &directions {
        let mut temp_board = board;
        for _ in 0..3 {
            temp_board &= temp_board >> direction;
        }
        if temp_board != 0 {
            return true;
        }
    }
    return false;
}

pub fn get_height(board: u64, col: usize) -> usize {
    let board = board >> col;
    for i in 0..ROWS {
        if board >> (i * 8) & 1 == 0 {
            return i;
        }
    }
    return ROWS;
}
