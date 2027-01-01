//! First-fit grouping of qubit-wise compatible measurements.

use crate::{
    ffi::{buffer, buffer_mut},
    pauli_words::digit,
};

fn group(words: &[u8], width: usize, assignment: &mut [usize], bases: &mut [u8]) -> Option<usize> {
    let stride = 2 * width.div_ceil(64);
    let mut table = Vec::<u64>::new();
    let mut word = vec![0; stride];
    for (input, output) in words.chunks_exact(width).zip(assignment) {
        word.fill(0);
        for (wire, &axis) in input.iter().enumerate() {
            let data = match axis {
                b'I' => 0,
                b'X' => 1,
                b'Z' => 2,
                b'Y' => 3,
                _ => return None,
            };
            let offset = 2 * (wire / 64);
            let bit = wire % 64;
            word[offset] |= (data & 1) << bit;
            word[offset + 1] |= (data >> 1) << bit;
        }
        if let Some((index, basis)) =
            table
                .chunks_exact_mut(stride)
                .enumerate()
                .find(|(_, basis)| {
                    basis
                        .chunks_exact(2)
                        .zip(word.chunks_exact(2))
                        .all(|(g, p)| {
                            (((g[0] ^ p[0]) | (g[1] ^ p[1])) & (g[0] | g[1]) & (p[0] | p[1])) == 0
                        })
                })
        {
            for (a, b) in basis.iter_mut().zip(&word) {
                *a |= b;
            }
            *output = index;
        } else {
            *output = table.len() / stride;
            table.extend_from_slice(&word);
        }
    }
    for (group, output) in table
        .chunks_exact(stride)
        .zip(bases.chunks_exact_mut(width))
    {
        for (wire, ch) in output.iter_mut().enumerate() {
            *ch = b"IXZY"[digit(group, wire)];
        }
    }
    Some(table.len() / stride)
}

/// Group contiguous ASCII Pauli words. Output buffers are caller-owned and
/// sized for at most one group per word.
#[no_mangle]
pub unsafe extern "C" fn openqml_group_measurements(
    words: *const u8,
    count: usize,
    width: usize,
    assignment: *mut usize,
    bases: *mut u8,
) -> usize {
    crate::ffi::catch_panic(usize::MAX - 1, || {
        let Some(bytes) = count.checked_mul(width) else {
            return 0;
        };
        if width == 0 || count == 0 {
            return 0;
        }
        let (Some(words), Some(assignment), Some(bases)) = (unsafe {
            (
                buffer(words, bytes),
                buffer_mut(assignment, count),
                buffer_mut(bases, bytes),
            )
        }) else {
            return 0;
        };
        group(words, width, assignment, bases).unwrap_or(0)
    })
}
