//! Fused phase materialization for Walsh evaluation of diagonal circuits.

use std::{mem::MaybeUninit, thread};

use crate::ffi::{buffer, buffer_mut};

fn phase_chunk(angles: &[f64], out: &mut [MaybeUninit<[f64; 2]>]) {
    for (&angle, pair) in angles.iter().zip(out) {
        let (sin, cos) = angle.sin_cos();
        pair.write([cos, -sin]);
    }
}

#[no_mangle]
pub unsafe extern "C" fn openqml_iqp_phases(
    phases: *const f64,
    output: *mut f64,
    length: usize,
) -> usize {
    crate::ffi::catch_panic(usize::MAX - 1, || {
        let (Some(phases), Some(output)) = (unsafe {
            (
                buffer(phases, length),
                // Python allocates an empty NumPy buffer. Only a successful
                // return tells the caller every complex lane was initialized.
                buffer_mut(output.cast::<MaybeUninit<[f64; 2]>>(), length),
            )
        }) else {
            return 0;
        };
        if length == 0 {
            return 0;
        }
        // Keep small vectors on the calling thread, with large vectors distributed
        // across disjoint contiguous slices of the two buffers.
        let workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .min((length / 32768).max(1));
        let chunk_size = length.div_ceil(workers);
        thread::scope(|scope| {
            let (first, rest) = output.split_at_mut(chunk_size);
            let (angles, tail) = phases.split_at(chunk_size);
            for (block, dest) in tail.chunks(chunk_size).zip(rest.chunks_mut(chunk_size)) {
                if thread::Builder::new()
                    .spawn_scoped(scope, move || phase_chunk(block, dest))
                    .is_err()
                {
                    return 0;
                }
            }
            phase_chunk(angles, first);
            length.div_ceil(chunk_size)
        })
    })
}
