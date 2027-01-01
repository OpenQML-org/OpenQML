//! Numerical kernels behind OpenQML's optional CPU Rust library.

mod bitstring_krylov;
mod ffi;
mod fusion;
mod iqp;
mod lindblad;
mod measurement;
mod mps_sampling;
mod pauli_propagate;
mod pauli_sampling;
mod pauli_state;
mod pauli_words;
mod qldpc;
mod random;
mod rewind;
mod stabilizer;
mod thermal;

#[no_mangle]
pub extern "C" fn openqml_rust_abi_version() -> u32 {
    10
}
