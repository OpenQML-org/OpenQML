//! Draw independent samples directly from packed conditional tables.

use std::thread;

use crate::{
    ffi::{buffer, buffer_mut},
    random::SplitMix64,
};

#[repr(C)]
pub struct Input {
    order: *const usize,
    parents: *const usize,
    parent_offsets: *const usize,
    probabilities: *const f64,
    probability_offsets: *const usize,
    width: usize,
    parent_count: usize,
    probability_count: usize,
    shots: usize,
    workers: usize,
    seed: u64,
}

struct Conditional<'a> {
    wire: usize,
    parents: &'a [usize],
    probabilities: &'a [f64],
}

fn draw(tables: &[Conditional], output: &mut [u8], start: usize, seed: u64) {
    for (offset, row) in output.chunks_exact_mut(tables.len()).enumerate() {
        let mut rng = SplitMix64(seed ^ ((start + offset) as u64).wrapping_mul(0xd2b74407b1ce6e93));
        for conditional in tables {
            let mut index = 0;
            for &wire in conditional.parents {
                index = (index << 1) | usize::from(row[wire]);
            }
            let p = conditional.probabilities[index];
            row[conditional.wire] = u8::from(rng.uniform() < p);
        }
    }
}

unsafe fn sample(input: &Input, output: *mut u8) -> Result<(), i32> {
    let width = input.width;
    let offsets = width.checked_add(1).ok_or(1)?;
    if width == 0 || input.shots == 0 {
        return Err(1);
    }
    let (order, parents, parent_offsets, probabilities, probability_offsets, output) = unsafe {
        (
            buffer(input.order, width).ok_or(1)?,
            buffer(input.parents, input.parent_count).ok_or(1)?,
            buffer(input.parent_offsets, offsets).ok_or(1)?,
            buffer(input.probabilities, input.probability_count).ok_or(1)?,
            buffer(input.probability_offsets, offsets).ok_or(1)?,
            buffer_mut(output, width.checked_mul(input.shots).ok_or(1)?).ok_or(1)?,
        )
    };
    let mut seen = vec![false; width];
    let mut tables = Vec::with_capacity(width);
    for (row, &wire) in order.iter().enumerate() {
        let context = parents
            .get(parent_offsets[row]..parent_offsets[row + 1])
            .ok_or(1)?;
        let values = probabilities
            .get(probability_offsets[row]..probability_offsets[row + 1])
            .ok_or(1)?;
        if wire >= width
            || seen[wire]
            || context.iter().any(|&q| q >= width || !seen[q])
            || context.len() >= usize::BITS as usize
            || values.len() != 1 << context.len()
            || values.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(1);
        }
        tables.push(Conditional {
            wire,
            parents: context,
            probabilities: values,
        });
        seen[wire] = true;
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let requested = if input.workers == 0 {
        available
    } else {
        input.workers.min(available)
    };
    let workers = requested.min(input.shots.div_ceil(2048));
    if workers <= 1 {
        draw(&tables, output, 0, input.seed);
        return Ok(());
    }
    let rows = input.shots.div_ceil(workers);
    let seed = input.seed;
    thread::scope(|scope| {
        for (part, output) in output.chunks_mut(rows * width).enumerate() {
            let tables = &tables;
            thread::Builder::new()
                .spawn_scoped(scope, move || {
                    draw(tables, output, part * rows, seed);
                })
                .map_err(|_| 4)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_sample_pauli(input: *const Input, output: *mut u8) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() {
            return 1;
        }
        match unsafe { sample(&*input, output) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}
