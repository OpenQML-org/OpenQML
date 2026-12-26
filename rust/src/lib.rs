//! Numerical kernels behind OpenQML's optional CPU Rust library.

mod ffi;
mod lindblad;
mod rewind;

#[no_mangle]
pub extern "C" fn openqml_rust_abi_version() -> u32 {
    2
}
