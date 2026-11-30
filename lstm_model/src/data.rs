// Generated from the trained uBLOOM model's flatbuffer; do not edit.
//
// Every value here is precomputed from that flatbuffer: weights, and the
// integer multiplier/shift pairs that TensorFlow Lite Micro (TFLM) derives at
// Prepare() time. Folding them in is what lets the Rust model run without
// floating point. The generator is not included in this repository.

#![allow(clippy::unreadable_literal)]

/// Hidden units per gate, and the resulting gate width.
pub const HIDDEN: usize = 7;
pub const GATES: usize = 28;
pub const TIMESTEPS: usize = 30;
pub const IN_PER_STEP: usize = 3;
pub const OUT_DIM: usize = 4;

/// A quantised multiplier: the multiplier has its fixed point at bit 31,
/// and a positive `shift` means the kernel must pre-shift the input left.
#[derive(Clone, Copy)]
pub struct Req {
    pub mult: i32,
    pub shift: i32,
}

/// FULLY_CONNECTED, which here never carries a bias (the gate bias is a
/// separate ADD of an int8 tensor).
#[derive(Clone, Copy)]
pub struct Fc {
    pub req: Req,
    pub zp_in: i32,
    pub zp_out: i32,
}

/// ADD as esp-nn implements it: pre-shift by 20, rescale both inputs,
/// add, rescale once more, offset.
#[derive(Clone, Copy)]
pub struct Add {
    pub left_shift: i32,
    pub in1: Req,
    pub in2: Req,
    pub out: Req,
    pub zp1: i32,
    pub zp2: i32,
    pub zp_out: i32,
}

/// MUL as esp-nn implements it.
#[derive(Clone, Copy)]
pub struct Mul {
    pub req: Req,
    pub zp1: i32,
    pub zp2: i32,
    pub zp_out: i32,
}

/// RELU requantises rather than merely clamping, so it needs all of these.
#[derive(Clone, Copy)]
pub struct Relu {
    pub req: Req,
    pub zp_in: i32,
    pub zp_out: i32,
    pub min: i32,
    pub max: i32,
}

/// Everything one timestep of the cell needs.
/// It follows the call sequence of the TFLM LSTM kernel.
#[derive(Clone, Copy)]
pub struct Step {
    pub fc_x: Fc,
    pub fc_h: Fc,
    pub add_z: Add,
    pub add_b: Add,
    pub relu_g: Relu,
    pub log_i: u8,
    pub log_f: u8,
    pub log_o: u8,
    pub mul_ig: Mul,
    pub mul_fc: Mul,
    pub add_c: Add,
    pub relu_c: Relu,
    pub mul_h: Mul,
    /// Step 29 multiplies the sigmoid by the cell state itself, with no
    /// RELU in between. `relu_c` is still present but unused there.
    pub relu_cell_state: bool,
}

// ---- weights -------------------------------------------------------

pub const W_X: [i8; 84] = [
    -38, -4, 12, 34, 35, -67, 46, -52, 26, -2, 13, 1, -59, 74, -8, -35, 1, 127, 60, -44, -22, 54,
    -40, 35, -66, 19, -105, 92, -59, 53, 27, 12, 0, 51, -19, 75, 69, -59, -61, -73, 25, 44, 79, -2,
    7, -109, 18, -57, 60, 103, 95, 31, -37, -16, -2, 51, 102, 60, -12, 91, 63, 112, 60, -13, -35,
    54, -6, 58, 17, 107, 18, 77, -47, -47, -121, -23, 82, -30, 66, -35, -70, 85, 62, 39,
];

pub const W_H: [i8; 196] = [
    18, 8, -47, 30, -11, 1, 54, -2, -31, -24, 22, -5, -10, -43, 38, -26, 13, 3, -12, 44, 9, -4, -3,
    42, 5, -32, -84, 29, 10, 93, -19, -7, 12, 4, -50, 35, 11, -36, 43, 53, -20, -20, -67, -35, 2,
    21, 63, 67, 9, -23, 11, 87, -9, 11, 50, 18, -127, 58, -59, 62, 20, -10, -87, -56, -43, -29,
    -19, -15, -8, -24, -4, 5, 35, -6, -1, 68, 37, -19, -57, 15, -97, 49, -26, -76, -42, 13, 34, 6,
    42, -38, -14, -36, -31, -11, -10, 58, -39, 19, 59, 15, 71, 72, -37, 26, -15, -66, -21, 9, 21,
    43, 26, -19, -40, -39, -4, -60, 38, -31, 25, 9, 28, 33, 28, -8, 3, 86, -59, -31, 26, -20, -2,
    10, -27, -40, 44, 23, -6, -18, -31, -12, 20, -62, 46, -73, 30, 22, -36, 1, 7, 27, -30, -10, 12,
    38, -33, 57, -42, -6, -16, 4, -35, 7, -53, 20, -16, 45, 14, -18, -8, -25, 34, 49, -72, -27,
    -15, -16, -11, -54, -29, 58, 79, 2, -3, 43, 24, 21, 22, 12, 15, 54, -63, 55, -7, 109, 50, -26,
];

pub const B_GATE: [i8; 28] = [
    -97, -73, -79, -98, -84, -101, -81, 127, 118, 119, 126, 107, 110, 118, -124, -91, -103, -128,
    -101, -112, -119, -94, -73, -89, -92, -83, -91, -90,
];

pub const W_HEAD: [i8; 49] = [
    35, -27, -46, 61, -40, 56, -70, -26, 33, -89, 19, -92, -63, -50, 19, 85, 30, 12, -109, -102,
    -95, 56, -66, 72, 47, 82, -36, -46, -6, 92, -49, 127, 22, -5, -108, 20, 33, 8, 8, 76, 35, 12,
    -23, 125, 99, -14, 105, 73, -9,
];

pub const W_OUT: [i8; 28] = [
    -127, 69, 16, 115, -104, 60, 32, 44, -73, -18, -55, -115, -14, 53, -29, 86, -119, 96, -66, 56,
    107, 10, -103, -7, -64, -39, -36, -15,
];

pub const B_OUT: [i32; 4] = [-536, -112, -649, -31];

// ---- output head ---------------------------------------------------

/// Dequantise the final int8 output: `(q - -66) * 0.019435478374361992`.
/// Written as bits so the constant is exactly the model's float, with no
/// decimal-rounding question and nothing for a linter to complain about.
pub const OUT_SCALE: f32 = f32::from_bits(0x3C9F3727);
pub const OUT_ZP: i32 = -66;

// ---- cell, one entry per timestep (30) ---------------------

pub const STEPS: [Step; 30] = [
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1946907488,
                shift: -6,
            },
            zp_in: -92,
            zp_out: -1,
        },
        fc_h: Fc {
            req: Req {
                mult: 1573565440,
                shift: -7,
            },
            zp_in: 0,
            zp_out: 0,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 2080924186,
                shift: -22,
            },
            out: Req {
                mult: 2134434678,
                shift: -19,
            },
            zp1: -1,
            zp2: 0,
            zp_out: -2,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1130996220,
                shift: -2,
            },
            out: Req {
                mult: 1093020589,
                shift: -18,
            },
            zp1: -2,
            zp2: -109,
            zp_out: -4,
        },
        relu_g: Relu {
            req: Req {
                mult: 2085413921,
                shift: 1,
            },
            zp_in: -4,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 0,
        log_f: 0,
        log_o: 0,
        mul_ig: Mul {
            req: Req {
                mult: 1909276423,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1817770622,
                shift: -27,
            },
            zp1: -128,
            zp2: 0,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1073741824,
                shift: 0,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1304465343,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1838483988,
                shift: -6,
            },
            zp_in: -92,
            zp_out: 0,
        },
        fc_h: Fc {
            req: Req {
                mult: 1205657893,
                shift: -7,
            },
            zp_in: -128,
            zp_out: -10,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1246980390,
                shift: -2,
            },
            out: Req {
                mult: 2135157205,
                shift: -19,
            },
            zp1: 0,
            zp2: -10,
            zp_out: -1,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 2136744888,
                shift: -3,
            },
            out: Req {
                mult: 1091935028,
                shift: -18,
            },
            zp1: -1,
            zp2: -109,
            zp_out: -3,
        },
        relu_g: Relu {
            req: Req {
                mult: 2102531465,
                shift: 1,
            },
            zp_in: -3,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 1,
        log_f: 1,
        log_o: 1,
        mul_ig: Mul {
            req: Req {
                mult: 1827110275,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1212985614,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1332230846,
                shift: -1,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1262841861,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1205269168,
                shift: -6,
            },
            zp_in: -92,
            zp_out: 9,
        },
        fc_h: Fc {
            req: Req {
                mult: 1137791214,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 5,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1584174899,
                shift: -2,
            },
            out: Req {
                mult: 2139386555,
                shift: -19,
            },
            zp1: 9,
            zp2: 5,
            zp_out: 8,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1403577102,
                shift: -3,
            },
            out: Req {
                mult: 1113301326,
                shift: -18,
            },
            zp1: 8,
            zp2: -109,
            zp_out: 4,
        },
        relu_g: Relu {
            req: Req {
                mult: 1112453841,
                shift: 2,
            },
            zp_in: 4,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 2,
        log_f: 2,
        log_o: 2,
        mul_ig: Mul {
            req: Req {
                mult: 1512926041,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1210955276,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1280134977,
                shift: -1,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1144144588,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 2031032629,
                shift: -7,
            },
            zp_in: -92,
            zp_out: 26,
        },
        fc_h: Fc {
            req: Req {
                mult: 1138448637,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 14,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1305554316,
                shift: -1,
            },
            out: Req {
                mult: 2029974589,
                shift: -19,
            },
            zp1: 26,
            zp2: 14,
            zp_out: 17,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1122123020,
                shift: -3,
            },
            out: Req {
                mult: 1215357920,
                shift: -18,
            },
            zp1: 17,
            zp2: -109,
            zp_out: 3,
        },
        relu_g: Relu {
            req: Req {
                mult: 1254268055,
                shift: 2,
            },
            zp_in: 3,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 3,
        log_f: 3,
        log_o: 3,
        mul_ig: Mul {
            req: Req {
                mult: 1423119362,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1689153261,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1087845694,
                shift: -1,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1135326082,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1860536529,
                shift: -7,
            },
            zp_in: -92,
            zp_out: 33,
        },
        fc_h: Fc {
            req: Req {
                mult: 2081173093,
                shift: -8,
            },
            zp_in: -128,
            zp_out: 24,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1676380442,
                shift: -1,
            },
            out: Req {
                mult: 1924521733,
                shift: -19,
            },
            zp1: 33,
            zp2: 24,
            zp_out: 16,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1949054514,
                shift: -4,
            },
            out: Req {
                mult: 1194633384,
                shift: -18,
            },
            zp1: 16,
            zp2: -109,
            zp_out: 4,
        },
        relu_g: Relu {
            req: Req {
                mult: 1472105763,
                shift: 2,
            },
            zp_in: 4,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 4,
        log_f: 4,
        log_o: 4,
        mul_ig: Mul {
            req: Req {
                mult: 1371740225,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2052605012,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1076662652,
                shift: -1,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1135390594,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1678366156,
                shift: -7,
            },
            zp_in: -92,
            zp_out: 40,
        },
        fc_h: Fc {
            req: Req {
                mult: 1920584551,
                shift: -8,
            },
            zp_in: -128,
            zp_out: 30,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1714334924,
                shift: -1,
            },
            out: Req {
                mult: 1941924520,
                shift: -19,
            },
            zp1: 40,
            zp2: 30,
            zp_out: 24,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1774116047,
                shift: -4,
            },
            out: Req {
                mult: 1182682026,
                shift: -18,
            },
            zp1: 24,
            zp2: -109,
            zp_out: 13,
        },
        relu_g: Relu {
            req: Req {
                mult: 1655970023,
                shift: 2,
            },
            zp_in: 13,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 5,
        log_f: 5,
        log_o: 5,
        mul_ig: Mul {
            req: Req {
                mult: 1350012429,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1075413891,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1080897921,
                shift: -1,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1138478077,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1502624384,
                shift: -7,
            },
            zp_in: -92,
            zp_out: 50,
        },
        fc_h: Fc {
            req: Req {
                mult: 1713230679,
                shift: -8,
            },
            zp_in: -128,
            zp_out: 35,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1713254289,
                shift: -1,
            },
            out: Req {
                mult: 1966725047,
                shift: -19,
            },
            zp1: 50,
            zp2: 35,
            zp_out: 35,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1608633269,
                shift: -4,
            },
            out: Req {
                mult: 1171594356,
                shift: -18,
            },
            zp1: 35,
            zp2: -109,
            zp_out: 27,
        },
        relu_g: Relu {
            req: Req {
                mult: 1879636001,
                shift: 2,
            },
            zp_in: 27,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 6,
        log_f: 6,
        log_o: 6,
        mul_ig: Mul {
            req: Req {
                mult: 1343091600,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1858501585,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1844481490,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1184406713,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1168248459,
                shift: -7,
            },
            zp_in: -92,
            zp_out: 53,
        },
        fc_h: Fc {
            req: Req {
                mult: 1712974227,
                shift: -8,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1479661482,
                shift: -1,
            },
            out: Req {
                mult: 2131197931,
                shift: -19,
            },
            zp1: 53,
            zp2: 44,
            zp_out: 52,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1355257965,
                shift: -4,
            },
            out: Req {
                mult: 1155015023,
                shift: -18,
            },
            zp1: 52,
            zp2: -109,
            zp_out: 46,
        },
        relu_g: Relu {
            req: Req {
                mult: 1112841703,
                shift: 3,
            },
            zp_in: 46,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 7,
        log_f: 7,
        log_o: 7,
        mul_ig: Mul {
            req: Req {
                mult: 1282199544,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1529804510,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1399476049,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1132334820,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1969538391,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 52,
        },
        fc_h: Fc {
            req: Req {
                mult: 1933566991,
                shift: -8,
            },
            zp_in: -128,
            zp_out: 47,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1622456785,
                shift: -1,
            },
            out: Req {
                mult: 2136658429,
                shift: -19,
            },
            zp1: 52,
            zp2: 47,
            zp_out: 51,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1145334969,
                shift: -4,
            },
            out: Req {
                mult: 1141630250,
                shift: -18,
            },
            zp1: 51,
            zp2: -109,
            zp_out: 46,
        },
        relu_g: Relu {
            req: Req {
                mult: 1941822896,
                shift: 2,
            },
            zp_in: 46,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 8,
        log_f: 8,
        log_o: 8,
        mul_ig: Mul {
            req: Req {
                mult: 1436603115,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1568113260,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1251518371,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1138689483,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1800129679,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 50,
        },
        fc_h: Fc {
            req: Req {
                mult: 1140611883,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 45,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1711692732,
                shift: -1,
            },
            out: Req {
                mult: 2137585046,
                shift: -19,
            },
            zp1: 50,
            zp2: 45,
            zp_out: 50,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 2094547242,
                shift: -5,
            },
            out: Req {
                mult: 1135483671,
                shift: -18,
            },
            zp1: 50,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1819515826,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 9,
        log_f: 9,
        log_o: 9,
        mul_ig: Mul {
            req: Req {
                mult: 1368122174,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1687182089,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1211579602,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1172192799,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1679201218,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 49,
        },
        fc_h: Fc {
            req: Req {
                mult: 1334377596,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 45,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1687555540,
                shift: -1,
            },
            out: Req {
                mult: 2138247554,
                shift: -19,
            },
            zp1: 49,
            zp2: 45,
            zp_out: 48,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1954446064,
                shift: -5,
            },
            out: Req {
                mult: 1131132887,
                shift: -18,
            },
            zp1: 48,
            zp2: -109,
            zp_out: 44,
        },
        relu_g: Relu {
            req: Req {
                mult: 1844679374,
                shift: 2,
            },
            zp_in: 44,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 10,
        log_f: 10,
        log_o: 10,
        mul_ig: Mul {
            req: Req {
                mult: 1297328015,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1950140473,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1231208905,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1223003011,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1624729426,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 47,
        },
        fc_h: Fc {
            req: Req {
                mult: 1419315747,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 46,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1620211065,
                shift: -1,
            },
            out: Req {
                mult: 2143803885,
                shift: -19,
            },
            zp1: 47,
            zp2: 46,
            zp_out: 46,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1895959540,
                shift: -5,
            },
            out: Req {
                mult: 1129326670,
                shift: -18,
            },
            zp1: 46,
            zp2: -109,
            zp_out: 42,
        },
        relu_g: Relu {
            req: Req {
                mult: 1919905528,
                shift: 2,
            },
            zp_in: 42,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 11,
        log_f: 11,
        log_o: 11,
        mul_ig: Mul {
            req: Req {
                mult: 1274200831,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1093545484,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1266515019,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1239224262,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1670150281,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 45,
        },
        fc_h: Fc {
            req: Req {
                mult: 1407149800,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1627891381,
                shift: -1,
            },
            out: Req {
                mult: 2143701195,
                shift: -19,
            },
            zp1: 45,
            zp2: 44,
            zp_out: 45,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1948869533,
                shift: -5,
            },
            out: Req {
                mult: 1130960410,
                shift: -18,
            },
            zp1: 45,
            zp2: -109,
            zp_out: 40,
        },
        relu_g: Relu {
            req: Req {
                mult: 1893792402,
                shift: 2,
            },
            zp_in: 40,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 12,
        log_f: 12,
        log_o: 12,
        mul_ig: Mul {
            req: Req {
                mult: 1311872985,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1093955749,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1234304451,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1243694609,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1672719713,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 41,
        },
        fc_h: Fc {
            req: Req {
                mult: 1399224132,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 43,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1603549478,
                shift: -1,
            },
            out: Req {
                mult: 2143695184,
                shift: -19,
            },
            zp1: 41,
            zp2: 43,
            zp_out: 41,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1951862287,
                shift: -5,
            },
            out: Req {
                mult: 1131053079,
                shift: -18,
            },
            zp1: 41,
            zp2: -109,
            zp_out: 36,
        },
        relu_g: Relu {
            req: Req {
                mult: 1904270328,
                shift: 2,
            },
            zp_in: 36,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 13,
        log_f: 13,
        log_o: 13,
        mul_ig: Mul {
            req: Req {
                mult: 1332992628,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1085011723,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1218772582,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1248905315,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1639311329,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 43,
        },
        fc_h: Fc {
            req: Req {
                mult: 1397939920,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 43,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1550133447,
                shift: -1,
            },
            out: Req {
                mult: 2143770718,
                shift: -19,
            },
            zp1: 43,
            zp2: 43,
            zp_out: 43,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1912946131,
                shift: -5,
            },
            out: Req {
                mult: 1129850698,
                shift: -18,
            },
            zp1: 43,
            zp2: -109,
            zp_out: 39,
        },
        relu_g: Relu {
            req: Req {
                mult: 1949375764,
                shift: 2,
            },
            zp_in: 39,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 14,
        log_f: 14,
        log_o: 14,
        mul_ig: Mul {
            req: Req {
                mult: 1356248170,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2048449191,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1140113236,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1196553027,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1578784557,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 47,
        },
        fc_h: Fc {
            req: Req {
                mult: 1405304101,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1624990938,
                shift: -1,
            },
            out: Req {
                mult: 2143907770,
                shift: -19,
            },
            zp1: 47,
            zp2: 44,
            zp_out: 46,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1842433974,
                shift: -5,
            },
            out: Req {
                mult: 1127678501,
                shift: -18,
            },
            zp1: 46,
            zp2: -109,
            zp_out: 42,
        },
        relu_g: Relu {
            req: Req {
                mult: 1867895781,
                shift: 2,
            },
            zp_in: 42,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 15,
        log_f: 15,
        log_o: 15,
        mul_ig: Mul {
            req: Req {
                mult: 1320214484,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2043854214,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1210186195,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1212559851,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1483600875,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 43,
        },
        fc_h: Fc {
            req: Req {
                mult: 1444262149,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1540558359,
                shift: -1,
            },
            out: Req {
                mult: 2144122840,
                shift: -19,
            },
            zp1: 43,
            zp2: 44,
            zp_out: 43,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1731528760,
                shift: -5,
            },
            out: Req {
                mult: 1124278974,
                shift: -18,
            },
            zp1: 43,
            zp2: -109,
            zp_out: 39,
        },
        relu_g: Relu {
            req: Req {
                mult: 1989454867,
                shift: 2,
            },
            zp_in: 39,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 16,
        log_f: 16,
        log_o: 16,
        mul_ig: Mul {
            req: Req {
                mult: 1277837649,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2127736499,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1241369217,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1206939007,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1465508884,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 44,
        },
        fc_h: Fc {
            req: Req {
                mult: 1449810584,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 45,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1537142661,
                shift: -1,
            },
            out: Req {
                mult: 2144163937,
                shift: -19,
            },
            zp1: 44,
            zp2: 45,
            zp_out: 43,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1710446160,
                shift: -5,
            },
            out: Req {
                mult: 1123635056,
                shift: -18,
            },
            zp1: 43,
            zp2: -109,
            zp_out: 40,
        },
        relu_g: Relu {
            req: Req {
                mult: 1985745432,
                shift: 2,
            },
            zp_in: 40,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 17,
        log_f: 17,
        log_o: 17,
        mul_ig: Mul {
            req: Req {
                mult: 1262568605,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2122530863,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1260159281,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1197023882,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1302971753,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 36,
        },
        fc_h: Fc {
            req: Req {
                mult: 1450758091,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 45,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1393270193,
                shift: -1,
            },
            out: Req {
                mult: 2144531458,
                shift: -19,
            },
            zp1: 36,
            zp2: 45,
            zp_out: 36,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1521004110,
                shift: -5,
            },
            out: Req {
                mult: 1117881920,
                shift: -18,
            },
            zp1: 36,
            zp2: -109,
            zp_out: 32,
        },
        relu_g: Relu {
            req: Req {
                mult: 1108365717,
                shift: 3,
            },
            zp_in: 32,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 18,
        log_f: 18,
        log_o: 18,
        mul_ig: Mul {
            req: Req {
                mult: 1277508451,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1973325415,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1158788966,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1123148135,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1161795986,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 43,
        },
        fc_h: Fc {
            req: Req {
                mult: 1362850180,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 42,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1533818718,
                shift: -1,
            },
            out: Req {
                mult: 2144850932,
                shift: -19,
            },
            zp1: 43,
            zp2: 42,
            zp_out: 43,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1356406777,
                shift: -5,
            },
            out: Req {
                mult: 1112930983,
                shift: -18,
            },
            zp1: 43,
            zp2: -109,
            zp_out: 40,
        },
        relu_g: Relu {
            req: Req {
                mult: 1965355488,
                shift: 2,
            },
            zp_in: 40,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 19,
        log_f: 19,
        log_o: 19,
        mul_ig: Mul {
            req: Req {
                mult: 1282989198,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1773924395,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1210850356,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1112787651,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1097610118,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 47,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413512169,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707105375,
                shift: -1,
            },
            out: Req {
                mult: 2144996081,
                shift: -19,
            },
            zp1: 47,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1281555948,
                shift: -5,
            },
            out: Req {
                mult: 1110694048,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1833664647,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 20,
        log_f: 20,
        log_o: 20,
        mul_ig: Mul {
            req: Req {
                mult: 1196519533,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2093122342,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1438486536,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1141635680,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1097698603,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 47,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413718804,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707072133,
                shift: -1,
            },
            out: Req {
                mult: 2144996014,
                shift: -19,
            },
            zp1: 47,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1281659220,
                shift: -5,
            },
            out: Req {
                mult: 1110697057,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1833839616,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196343563,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 1074304664,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1439195053,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1141161535,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1097832069,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413647193,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707180697,
                shift: -1,
            },
            out: Req {
                mult: 2144995712,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1281814874,
                shift: -5,
            },
            out: Req {
                mult: 1110701700,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1833647501,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196409357,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2147301769,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1438964017,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1141373102,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1097930305,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413519395,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707315917,
                shift: -1,
            },
            out: Req {
                mult: 2144995489,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1281929440,
                shift: -5,
            },
            out: Req {
                mult: 1110705117,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1833395718,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196523231,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2146944623,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1438530466,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1141745634,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098023055,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413408779,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707465195,
                shift: -1,
            },
            out: Req {
                mult: 2144995279,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282037608,
                shift: -5,
            },
            out: Req {
                mult: 1110708343,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1833145848,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196622500,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2146986740,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1438148787,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142096681,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098078168,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413289483,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707565252,
                shift: -1,
            },
            out: Req {
                mult: 2144995154,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282101883,
                shift: -5,
            },
            out: Req {
                mult: 1110710331,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1832945814,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196729971,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2146933690,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1437733607,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142424387,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098103518,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413219603,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707636572,
                shift: -1,
            },
            out: Req {
                mult: 2144995230,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282131526,
                shift: -5,
            },
            out: Req {
                mult: 1110711144,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1832819463,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196793462,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2147127739,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1437483871,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142633858,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098124859,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413176042,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707692354,
                shift: -1,
            },
            out: Req {
                mult: 2144995049,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282156335,
                shift: -5,
            },
            out: Req {
                mult: 1110711884,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1832728762,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196833030,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2147257009,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1437327005,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142764860,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098134374,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413137115,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707738653,
                shift: -1,
            },
            out: Req {
                mult: 2144995160,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282167512,
                shift: -5,
            },
            out: Req {
                mult: 1110712218,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1832654025,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196868643,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2147265775,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1437184066,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req {
                mult: 1073741824,
                shift: 1,
            },
            zp_in: -128,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142880612,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: true,
    },
    Step {
        fc_x: Fc {
            req: Req {
                mult: 1098133763,
                shift: -8,
            },
            zp_in: -92,
            zp_out: 48,
        },
        fc_h: Fc {
            req: Req {
                mult: 1413108434,
                shift: -7,
            },
            zp_in: -128,
            zp_out: 44,
        },
        add_z: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1707772658,
                shift: -1,
            },
            out: Req {
                mult: 2144995029,
                shift: -19,
            },
            zp1: 48,
            zp2: 44,
            zp_out: 47,
        },
        add_b: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1282166719,
                shift: -5,
            },
            out: Req {
                mult: 1110712194,
                shift: -18,
            },
            zp1: 47,
            zp2: -109,
            zp_out: 45,
        },
        relu_g: Relu {
            req: Req {
                mult: 1832601389,
                shift: 2,
            },
            zp_in: 45,
            zp_out: -128,
            min: -128,
            max: 127,
        },
        log_i: 21,
        log_f: 21,
        log_o: 21,
        mul_ig: Mul {
            req: Req {
                mult: 1196894902,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        mul_fc: Mul {
            req: Req {
                mult: 2147305832,
                shift: -8,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        add_c: Add {
            left_shift: 20,
            in1: Req {
                mult: 1073741824,
                shift: 0,
            },
            in2: Req {
                mult: 1437075730,
                shift: -2,
            },
            out: Req {
                mult: 1073741824,
                shift: -18,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_c: Relu {
            req: Req { mult: 0, shift: 0 },
            zp_in: 0,
            zp_out: 0,
            min: 0,
            max: 0,
        },
        mul_h: Mul {
            req: Req {
                mult: 1142966734,
                shift: -7,
            },
            zp1: -128,
            zp2: -128,
            zp_out: -128,
        },
        relu_cell_state: false,
    },
];

pub const HEAD_FC: Fc = Fc {
    req: Req {
        mult: 1479974330,
        shift: -6,
    },
    zp_in: -128,
    zp_out: -40,
};
pub const OUT_FC: Fc = Fc {
    req: Req {
        mult: 1214709056,
        shift: -5,
    },
    zp_in: -40,
    zp_out: -66,
};

// ---- sigmoid tables ------------------------------------------------
//
// TFLM's int8 LOGISTIC is gemmlowp integer code, so each table is
// byte-identical everywhere. The 30 timesteps requantise their gate
// inputs differently, but only a handful of distinct tables result;
// 22 are needed here.

pub const LOGISTIC: [[i8; 256]; 22] = [
    [
        -100, -99, -99, -98, -98, -97, -97, -96, -96, -96, -95, -95, -94, -94, -93, -93, -92, -92,
        -91, -90, -90, -89, -89, -88, -88, -87, -87, -86, -85, -85, -84, -84, -83, -82, -82, -81,
        -80, -80, -79, -78, -78, -77, -76, -76, -75, -74, -74, -73, -72, -71, -71, -70, -69, -68,
        -68, -67, -66, -65, -64, -64, -63, -62, -61, -60, -59, -59, -58, -57, -56, -55, -54, -53,
        -53, -52, -51, -50, -49, -48, -47, -46, -45, -44, -43, -42, -41, -40, -39, -38, -38, -37,
        -36, -35, -34, -33, -32, -31, -30, -29, -27, -26, -25, -24, -23, -22, -21, -20, -19, -18,
        -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5,
        6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30,
        31, 32, 33, 34, 35, 36, 37, 38, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
        53, 53, 54, 55, 56, 57, 58, 59, 59, 60, 61, 62, 63, 64, 64, 65, 66, 67, 68, 68, 69, 70, 71,
        71, 72, 73, 74, 74, 75, 76, 76, 77, 78, 78, 79, 80, 80, 81, 82, 82, 83, 84, 84, 85, 85, 86,
        87, 87, 88, 88, 89, 89, 90, 90, 91, 92, 92, 93, 93, 94, 94, 95, 95, 96, 96, 96, 97, 97, 98,
        98, 99, 99, 100, 100, 100, 101, 101, 102, 102, 102,
    ],
    [
        -103, -103, -102, -102, -101, -101, -100, -100, -100, -99, -99, -98, -98, -97, -97, -96,
        -96, -95, -95, -94, -94, -93, -93, -92, -92, -91, -90, -90, -89, -89, -88, -87, -87, -86,
        -86, -85, -84, -84, -83, -82, -82, -81, -80, -80, -79, -78, -78, -77, -76, -75, -75, -74,
        -73, -72, -72, -71, -70, -69, -68, -68, -67, -66, -65, -64, -63, -62, -62, -61, -60, -59,
        -58, -57, -56, -55, -54, -53, -52, -52, -51, -50, -49, -48, -47, -46, -45, -44, -43, -42,
        -41, -40, -39, -38, -37, -35, -34, -33, -32, -31, -30, -29, -28, -27, -26, -25, -24, -23,
        -21, -20, -19, -18, -17, -16, -15, -14, -12, -11, -10, -9, -8, -7, -6, -5, -3, -2, -1, 0,
        1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28,
        29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
        52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63, 64, 65, 66, 67, 68, 68, 69, 70, 71, 72,
        72, 73, 74, 75, 75, 76, 77, 78, 78, 79, 80, 80, 81, 82, 82, 83, 84, 84, 85, 86, 86, 87, 87,
        88, 89, 89, 90, 90, 91, 92, 92, 93, 93, 94, 94, 95, 95, 96, 96, 97, 97, 98, 98, 99, 99,
        100, 100, 100, 101, 101, 102, 102, 103, 103, 103, 104, 104, 105, 105,
    ],
    [
        -121, -120, -120, -120, -120, -119, -119, -119, -119, -119, -118, -118, -118, -118, -117,
        -117, -117, -116, -116, -116, -116, -115, -115, -115, -114, -114, -114, -113, -113, -112,
        -112, -112, -111, -111, -110, -110, -109, -109, -108, -108, -108, -107, -106, -106, -105,
        -105, -104, -104, -103, -103, -102, -101, -101, -100, -99, -99, -98, -97, -97, -96, -95,
        -94, -93, -93, -92, -91, -90, -89, -88, -88, -87, -86, -85, -84, -83, -82, -81, -80, -79,
        -78, -77, -75, -74, -73, -72, -71, -70, -68, -67, -66, -65, -64, -62, -61, -60, -58, -57,
        -56, -54, -53, -51, -50, -48, -47, -45, -44, -42, -41, -39, -38, -36, -35, -33, -32, -30,
        -28, -27, -25, -24, -22, -20, -19, -17, -15, -14, -12, -10, -8, -7, -5, -3, -2, 0, 2, 3, 5,
        7, 8, 10, 12, 14, 15, 17, 19, 20, 22, 24, 25, 27, 28, 30, 32, 33, 35, 36, 38, 39, 41, 42,
        44, 45, 47, 48, 50, 51, 53, 54, 56, 57, 58, 60, 61, 62, 64, 65, 66, 67, 68, 70, 71, 72, 73,
        74, 75, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 88, 89, 90, 91, 92, 93, 93, 94, 95,
        96, 97, 97, 98, 99, 99, 100, 101, 101, 102, 103, 103, 104, 104, 105, 105, 106, 106, 107,
        108, 108, 108, 109, 109, 110, 110, 111, 111, 112, 112, 112, 113, 113, 114, 114, 114, 115,
        115, 115, 116, 116, 116, 116, 117, 117, 117, 118, 118, 118, 118, 119,
    ],
    [
        -123, -123, -123, -123, -123, -123, -122, -122, -122, -122, -122, -122, -121, -121, -121,
        -121, -120, -120, -120, -120, -120, -119, -119, -119, -118, -118, -118, -118, -117, -117,
        -117, -116, -116, -116, -115, -115, -115, -114, -114, -113, -113, -112, -112, -112, -111,
        -111, -110, -110, -109, -108, -108, -107, -107, -106, -106, -105, -104, -104, -103, -102,
        -102, -101, -100, -99, -98, -98, -97, -96, -95, -94, -93, -92, -92, -91, -90, -89, -88,
        -86, -85, -84, -83, -82, -81, -80, -79, -77, -76, -75, -74, -72, -71, -69, -68, -67, -65,
        -64, -62, -61, -59, -58, -56, -55, -53, -51, -50, -48, -46, -45, -43, -41, -40, -38, -36,
        -34, -32, -31, -29, -27, -25, -23, -21, -19, -17, -15, -14, -12, -10, -8, -6, -4, -2, 0, 2,
        4, 6, 8, 10, 12, 14, 15, 17, 19, 21, 23, 25, 27, 29, 31, 32, 34, 36, 38, 40, 41, 43, 45,
        46, 48, 50, 51, 53, 55, 56, 58, 59, 61, 62, 64, 65, 67, 68, 69, 71, 72, 74, 75, 76, 77, 79,
        80, 81, 82, 83, 84, 85, 86, 88, 89, 90, 91, 92, 92, 93, 94, 95, 96, 97, 98, 98, 99, 100,
        101, 102, 102, 103, 104, 104, 105, 106, 106, 107, 107, 108, 108, 109, 110, 110, 111, 111,
        112, 112, 112, 113, 113, 114, 114, 115, 115, 115, 116, 116, 116, 117, 117, 117, 118, 118,
        118, 118, 119, 119, 119, 120, 120, 120, 120, 120, 121, 121, 121, 121, 122, 122, 122, 122,
        122,
    ],
    [
        -126, -126, -126, -125, -125, -125, -125, -125, -125, -125, -125, -125, -124, -124, -124,
        -124, -124, -124, -124, -124, -123, -123, -123, -123, -123, -122, -122, -122, -122, -122,
        -121, -121, -121, -121, -120, -120, -120, -120, -119, -119, -119, -118, -118, -118, -117,
        -117, -117, -116, -116, -115, -115, -114, -114, -114, -113, -113, -112, -111, -111, -110,
        -110, -109, -108, -108, -107, -106, -106, -105, -104, -103, -103, -102, -101, -100, -99,
        -98, -97, -96, -95, -94, -93, -92, -91, -90, -89, -88, -86, -85, -84, -83, -81, -80, -78,
        -77, -75, -74, -72, -71, -69, -68, -66, -64, -63, -61, -59, -57, -55, -54, -52, -50, -48,
        -46, -44, -42, -40, -38, -36, -33, -31, -29, -27, -25, -23, -20, -18, -16, -14, -11, -9,
        -7, -5, -2, 0, 2, 5, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 31, 33, 36, 38, 40, 42, 44,
        46, 48, 50, 52, 54, 55, 57, 59, 61, 63, 64, 66, 68, 69, 71, 72, 74, 75, 77, 78, 80, 81, 83,
        84, 85, 86, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 103, 104,
        105, 106, 106, 107, 108, 108, 109, 110, 110, 111, 111, 112, 113, 113, 114, 114, 114, 115,
        115, 116, 116, 117, 117, 117, 118, 118, 118, 119, 119, 119, 120, 120, 120, 120, 121, 121,
        121, 121, 122, 122, 122, 122, 122, 123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124,
        124, 124, 125, 125, 125,
    ],
    [
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126,
        -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -125,
        -125, -125, -125, -124, -124, -124, -124, -124, -124, -124, -123, -123, -123, -123, -123,
        -122, -122, -122, -122, -121, -121, -121, -121, -120, -120, -120, -119, -119, -119, -118,
        -118, -118, -117, -117, -116, -116, -115, -115, -114, -114, -113, -113, -112, -112, -111,
        -110, -110, -109, -108, -108, -107, -106, -105, -105, -104, -103, -102, -101, -100, -99,
        -98, -97, -96, -95, -93, -92, -91, -90, -88, -87, -86, -84, -83, -81, -80, -78, -77, -75,
        -73, -72, -70, -68, -66, -64, -62, -61, -59, -57, -54, -52, -50, -48, -46, -44, -41, -39,
        -37, -35, -32, -30, -27, -25, -23, -20, -18, -15, -13, -10, -8, -5, -3, 0, 3, 5, 8, 10, 13,
        15, 18, 20, 23, 25, 27, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50, 52, 54, 57, 59, 61, 62, 64,
        66, 68, 70, 72, 73, 75, 77, 78, 80, 81, 83, 84, 86, 87, 88, 90, 91, 92, 93, 95, 96, 97, 98,
        99, 100, 101, 102, 103, 104, 105, 105, 106, 107, 108, 108, 109, 110, 110, 111, 112, 112,
        113, 113, 114, 114, 115, 115, 116, 116, 117, 117, 118, 118, 118, 119, 119, 119, 120, 120,
        120, 121, 121, 121, 121, 122, 122, 122, 122, 123, 123, 123, 123, 123, 124, 124, 124, 124,
        124, 124, 124, 125, 125, 125, 125, 125, 125,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126, -126,
        -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -125, -125, -125, -124, -124,
        -124, -124, -124, -124, -123, -123, -123, -123, -123, -122, -122, -122, -122, -121, -121,
        -121, -120, -120, -120, -119, -119, -119, -118, -118, -117, -117, -116, -116, -115, -115,
        -114, -114, -113, -112, -112, -111, -110, -110, -109, -108, -107, -106, -105, -104, -103,
        -102, -101, -100, -99, -98, -97, -96, -94, -93, -92, -90, -89, -88, -86, -84, -83, -81,
        -79, -78, -76, -74, -72, -70, -68, -66, -64, -62, -60, -58, -55, -53, -51, -48, -46, -43,
        -41, -38, -36, -33, -30, -28, -25, -22, -20, -17, -14, -11, -8, -6, -3, 0, 3, 6, 8, 11, 14,
        17, 20, 22, 25, 28, 30, 33, 36, 38, 41, 43, 46, 48, 51, 53, 55, 58, 60, 62, 64, 66, 68, 70,
        72, 74, 76, 78, 79, 81, 83, 84, 86, 88, 89, 90, 92, 93, 94, 96, 97, 98, 99, 100, 101, 102,
        103, 104, 105, 106, 107, 108, 109, 110, 110, 111, 112, 112, 113, 114, 114, 115, 115, 116,
        116, 117, 117, 118, 118, 119, 119, 119, 120, 120, 120, 121, 121, 121, 122, 122, 122, 122,
        123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124, 125, 125, 125,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -126, -126, -126, -126, -126, -126, -126, -126, -126, -125, -125, -125,
        -125, -125, -125, -125, -124, -124, -124, -124, -124, -123, -123, -123, -122, -122, -122,
        -122, -121, -121, -120, -120, -120, -119, -119, -118, -118, -117, -117, -116, -115, -115,
        -114, -113, -113, -112, -111, -110, -109, -108, -107, -106, -105, -104, -103, -102, -101,
        -99, -98, -96, -95, -93, -92, -90, -88, -87, -85, -83, -81, -79, -76, -74, -72, -70, -67,
        -65, -62, -59, -57, -54, -51, -48, -45, -42, -39, -36, -33, -30, -27, -23, -20, -17, -14,
        -10, -7, -3, 0, 3, 7, 10, 14, 17, 20, 23, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 59,
        62, 65, 67, 70, 72, 74, 76, 79, 81, 83, 85, 87, 88, 90, 92, 93, 95, 96, 98, 99, 101, 102,
        103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 113, 114, 115, 115, 116, 117, 117,
        118, 118, 119, 119, 120, 120, 120, 121, 121, 122, 122, 122, 122, 123, 123, 123, 124, 124,
        124, 124, 124, 125,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -127, -126, -126, -126, -126, -126, -126, -126, -126, -125, -125, -125,
        -125, -125, -124, -124, -124, -124, -123, -123, -123, -122, -122, -122, -121, -121, -120,
        -120, -119, -119, -118, -118, -117, -116, -116, -115, -114, -113, -112, -111, -110, -109,
        -108, -107, -106, -104, -103, -101, -100, -98, -97, -95, -93, -91, -89, -87, -84, -82, -80,
        -77, -75, -72, -69, -66, -63, -60, -57, -53, -50, -47, -43, -39, -36, -32, -28, -24, -20,
        -16, -12, -8, -4, 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39, 43, 47, 50, 53, 57, 60, 63, 66,
        69, 72, 75, 77, 80, 82, 84, 87, 89, 91, 93, 95, 97, 98, 100, 101, 103, 104, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116, 116, 117, 118, 118, 119, 119, 120, 120, 121, 121,
        122, 122, 122, 123, 123, 123, 124, 124, 124, 124, 125, 125, 125, 125, 125, 126, 126, 126,
        126, 126, 126, 126, 126, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126,
        -126, -126, -125, -125, -125, -125, -125, -124, -124, -124, -124, -123, -123, -123, -122,
        -122, -121, -121, -120, -120, -119, -119, -118, -117, -117, -116, -115, -114, -113, -112,
        -111, -110, -109, -108, -106, -105, -103, -102, -100, -98, -96, -94, -92, -90, -88, -85,
        -83, -80, -77, -74, -71, -68, -65, -61, -58, -54, -51, -47, -43, -39, -35, -31, -26, -22,
        -18, -13, -9, -4, 0, 4, 9, 13, 18, 22, 26, 31, 35, 39, 43, 47, 51, 54, 58, 61, 65, 68, 71,
        74, 77, 80, 83, 85, 88, 90, 92, 94, 96, 98, 100, 102, 103, 105, 106, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 117, 117, 118, 119, 119, 120, 120, 121, 121, 122, 122, 123, 123,
        123, 124, 124, 124, 124, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 127,
        127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126,
        -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -124, -124, -123,
        -123, -123, -122, -122, -121, -121, -120, -120, -119, -118, -118, -117, -116, -115, -114,
        -113, -112, -111, -109, -108, -107, -105, -104, -102, -100, -98, -96, -94, -92, -89, -87,
        -84, -81, -78, -75, -72, -69, -65, -62, -58, -54, -50, -46, -42, -37, -33, -28, -24, -19,
        -14, -10, -5, 0, 5, 10, 14, 19, 24, 28, 33, 37, 42, 46, 50, 54, 58, 62, 65, 69, 72, 75, 78,
        81, 84, 87, 89, 92, 94, 96, 98, 100, 102, 104, 105, 107, 108, 109, 111, 112, 113, 114, 115,
        116, 117, 118, 118, 119, 120, 120, 121, 121, 122, 122, 123, 123, 123, 124, 124, 124, 124,
        125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126,
        -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -124, -124, -123,
        -123, -122, -122, -121, -121, -120, -120, -119, -118, -118, -117, -116, -115, -114, -113,
        -112, -111, -110, -108, -107, -105, -104, -102, -100, -98, -96, -94, -91, -89, -86, -83,
        -80, -77, -74, -71, -67, -63, -60, -56, -51, -47, -43, -38, -34, -29, -24, -20, -15, -10,
        -5, 0, 5, 10, 15, 20, 24, 29, 34, 38, 43, 47, 51, 56, 60, 63, 67, 71, 74, 77, 80, 83, 86,
        89, 91, 94, 96, 98, 100, 102, 104, 105, 107, 108, 110, 111, 112, 113, 114, 115, 116, 117,
        118, 118, 119, 120, 120, 121, 121, 122, 122, 123, 123, 124, 124, 124, 124, 125, 125, 125,
        125, 126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126,
        -126, -126, -125, -125, -125, -125, -125, -124, -124, -124, -123, -123, -123, -122, -122,
        -121, -121, -120, -120, -119, -118, -118, -117, -116, -115, -114, -113, -112, -111, -110,
        -108, -107, -105, -104, -102, -100, -98, -96, -94, -92, -89, -87, -84, -82, -79, -76, -72,
        -69, -65, -62, -58, -54, -50, -46, -42, -37, -33, -28, -24, -19, -14, -10, -5, 0, 5, 10,
        14, 19, 24, 28, 33, 37, 42, 46, 50, 54, 58, 62, 65, 69, 72, 76, 79, 82, 84, 87, 89, 92, 94,
        96, 98, 100, 102, 104, 105, 107, 108, 110, 111, 112, 113, 114, 115, 116, 117, 118, 118,
        119, 120, 120, 121, 121, 122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125, 125, 125,
        126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126, -126, -126, -125, -125,
        -125, -125, -125, -124, -124, -124, -123, -123, -123, -122, -122, -121, -121, -120, -120,
        -119, -118, -118, -117, -116, -115, -114, -113, -112, -111, -110, -108, -107, -105, -104,
        -102, -100, -98, -96, -94, -92, -89, -87, -84, -81, -78, -75, -72, -69, -65, -62, -58, -54,
        -50, -46, -42, -37, -33, -28, -24, -19, -14, -10, -5, 0, 5, 10, 14, 19, 24, 28, 33, 37, 42,
        46, 50, 54, 58, 62, 65, 69, 72, 75, 78, 81, 84, 87, 89, 92, 94, 96, 98, 100, 102, 104, 105,
        107, 108, 110, 111, 112, 113, 114, 115, 116, 117, 118, 118, 119, 120, 120, 121, 121, 122,
        122, 123, 123, 123, 124, 124, 124, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126,
        126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126,
        -126, -126, -125, -125, -125, -125, -125, -124, -124, -124, -123, -123, -123, -122, -122,
        -121, -121, -120, -120, -119, -118, -117, -117, -116, -115, -114, -113, -112, -110, -109,
        -108, -106, -105, -103, -101, -99, -97, -95, -93, -91, -88, -85, -83, -80, -77, -73, -70,
        -67, -63, -59, -55, -51, -47, -43, -38, -34, -29, -24, -19, -15, -10, -5, 0, 5, 10, 15, 19,
        24, 29, 34, 38, 43, 47, 51, 55, 59, 63, 67, 70, 73, 77, 80, 83, 85, 88, 91, 93, 95, 97, 99,
        101, 103, 105, 106, 108, 109, 110, 112, 113, 114, 115, 116, 117, 117, 118, 119, 120, 120,
        121, 121, 122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125, 125, 125, 126, 126, 126,
        126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -126, -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -124,
        -123, -123, -123, -122, -122, -121, -121, -120, -119, -119, -118, -117, -116, -115, -114,
        -113, -112, -111, -110, -108, -107, -105, -103, -101, -99, -97, -95, -93, -90, -88, -85,
        -82, -79, -76, -72, -69, -65, -61, -57, -53, -49, -44, -40, -35, -30, -25, -20, -15, -10,
        -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 44, 49, 53, 57, 61, 65, 69, 72, 76, 79, 82, 85, 88,
        90, 93, 95, 97, 99, 101, 103, 105, 107, 108, 110, 111, 112, 113, 114, 115, 116, 117, 118,
        119, 119, 120, 121, 121, 122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125, 125, 126,
        126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -124,
        -123, -123, -123, -122, -122, -121, -120, -120, -119, -118, -118, -117, -116, -115, -113,
        -112, -111, -110, -108, -106, -105, -103, -101, -99, -96, -94, -91, -89, -86, -83, -79,
        -76, -72, -68, -64, -60, -56, -51, -47, -42, -37, -32, -27, -22, -16, -11, -5, 0, 5, 11,
        16, 22, 27, 32, 37, 42, 47, 51, 56, 60, 64, 68, 72, 76, 79, 83, 86, 89, 91, 94, 96, 99,
        101, 103, 105, 106, 108, 110, 111, 112, 113, 115, 116, 117, 118, 118, 119, 120, 120, 121,
        122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -127, -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124,
        -124, -124, -123, -123, -122, -122, -121, -121, -120, -119, -119, -118, -117, -116, -115,
        -114, -113, -112, -110, -109, -107, -105, -103, -101, -99, -97, -95, -92, -89, -86, -83,
        -80, -77, -73, -69, -65, -61, -57, -52, -47, -43, -38, -32, -27, -22, -16, -11, -6, 0, 6,
        11, 16, 22, 27, 32, 38, 43, 47, 52, 57, 61, 65, 69, 73, 77, 80, 83, 86, 89, 92, 95, 97, 99,
        101, 103, 105, 107, 109, 110, 112, 113, 114, 115, 116, 117, 118, 119, 119, 120, 121, 121,
        122, 122, 123, 123, 124, 124, 124, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -127, -126, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -123,
        -123, -122, -122, -121, -121, -120, -119, -118, -117, -116, -115, -114, -112, -111, -109,
        -107, -106, -103, -101, -99, -96, -93, -90, -87, -84, -80, -76, -72, -67, -63, -58, -53,
        -48, -42, -36, -31, -25, -19, -12, -6, 0, 6, 12, 19, 25, 31, 36, 42, 48, 53, 58, 63, 67,
        72, 76, 80, 84, 87, 90, 93, 96, 99, 101, 103, 106, 107, 109, 111, 112, 114, 115, 116, 117,
        118, 119, 120, 121, 121, 122, 122, 123, 123, 124, 124, 125, 125, 125, 125, 126, 126, 126,
        126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -127, -127, -127, -127, -127, -127, -127, -127,
        -127, -127, -126, -126, -126, -126, -125, -125, -125, -125, -124, -124, -123, -123, -122,
        -121, -121, -120, -119, -118, -117, -115, -114, -113, -111, -109, -107, -105, -102, -100,
        -97, -94, -90, -87, -83, -79, -74, -69, -64, -59, -53, -47, -41, -34, -28, -21, -14, -7, 0,
        7, 14, 21, 28, 34, 41, 47, 53, 59, 64, 69, 74, 79, 83, 87, 90, 94, 97, 100, 102, 105, 107,
        109, 111, 113, 114, 115, 117, 118, 119, 120, 121, 121, 122, 123, 123, 124, 124, 125, 125,
        125, 125, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126, -125,
        -125, -125, -124, -124, -123, -123, -122, -121, -120, -120, -119, -117, -116, -115, -113,
        -112, -110, -108, -105, -103, -100, -97, -94, -90, -86, -82, -77, -72, -67, -62, -56, -50,
        -43, -36, -29, -22, -15, -7, 0, 7, 15, 22, 29, 36, 43, 50, 56, 62, 67, 72, 77, 82, 86, 90,
        94, 97, 100, 103, 105, 108, 110, 112, 113, 115, 116, 117, 119, 120, 120, 121, 122, 123,
        123, 124, 124, 125, 125, 125, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
    [
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
        -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126, -125,
        -125, -125, -124, -124, -123, -123, -122, -121, -120, -120, -119, -117, -116, -115, -113,
        -112, -110, -108, -105, -103, -100, -97, -94, -90, -86, -82, -77, -72, -67, -62, -56, -49,
        -43, -36, -29, -22, -15, -7, 0, 7, 15, 22, 29, 36, 43, 49, 56, 62, 67, 72, 77, 82, 86, 90,
        94, 97, 100, 103, 105, 108, 110, 112, 113, 115, 116, 117, 119, 120, 120, 121, 122, 123,
        123, 124, 124, 125, 125, 125, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
        127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    ],
];
