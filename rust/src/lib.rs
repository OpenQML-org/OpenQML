//! Numerical kernels behind OpenQML's optional CPU Rust library.

mod lindblad;

#[no_mangle]
pub extern "C" fn openqml_rust_abi_version() -> u32 {
    1
}
