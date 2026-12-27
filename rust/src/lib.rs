//! Numerical kernels behind OpenQML's optional CPU Rust library.

mod ffi;
mod lindblad;
mod pauli_words;
mod rewind;

#[no_mangle]
pub extern "C" fn openqml_rust_abi_version() -> u32 {
    4
}
