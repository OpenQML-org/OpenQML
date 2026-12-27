//! Numerical kernels behind OpenQML's optional CPU Rust library.

mod bitstring_krylov;
mod ffi;
mod lindblad;
mod measurement;
mod pauli_propagate;
mod pauli_sampling;
mod pauli_state;
mod pauli_words;
mod random;
mod rewind;

#[no_mangle]
pub extern "C" fn openqml_rust_abi_version() -> u32 {
    5
}
