//! Exact whole-register draws from a right-canonical qubit MPS.

use std::{ops::Range, thread};

use crate::ffi::{buffer, buffer_mut};

type Amplitude = [f64; 2];

#[repr(C)]
pub struct Input {
    bonds: *const usize,
    tensors: *const Amplitude,
    draws: *const f64,
    sites: usize,
    amplitudes: usize,
    shots: usize,
    workers: usize,
}

struct Site<'a> {
    left: usize,
    right: usize,
    values: &'a [Amplitude],
}

fn contract(site: &Site, prefix: &[Amplitude], choices: &mut [Amplitude]) -> [f64; 2] {
    choices.fill([0.0; 2]);
    for (&[re, im], row) in prefix.iter().zip(site.values.chunks_exact(2 * site.right)) {
        for (&[a, b], out) in row.iter().zip(choices.iter_mut()) {
            out[0] += re * a - im * b;
            out[1] += re * b + im * a;
        }
    }
    let norm = |branch: &[Amplitude]| branch.iter().map(|&[a, b]| a * a + b * b).sum();
    [norm(&choices[..site.right]), norm(&choices[site.right..])]
}

fn draw(sites: &[Site], draws: &[f64], output: &mut [u8]) -> Result<(), i32> {
    let width = sites.len();
    let mut rows: Vec<usize> = (0..output.len() / width).collect();
    let mut groups: Vec<Range<usize>> = Vec::new();
    groups.push(0..rows.len());
    let mut children = Vec::new();
    let mut prefixes = vec![[1.0, 0.0]];
    let mut next = Vec::new();
    let max_right = sites.iter().map(|s| s.right).max().ok_or(1)?;
    let mut choices = vec![[0.0; 2]; 2 * max_right];
    for (wire, site) in sites.iter().enumerate() {
        let branches = &mut choices[..2 * site.right];
        for (group, prefix) in groups.iter().zip(prefixes.chunks_exact(site.left)) {
            let [zero, one] = contract(site, prefix, branches);
            let total = zero + one;
            if !total.is_finite() || total <= 0.0 {
                return Err(3);
            }
            let threshold = zero / total;
            let mut split = group.start;
            // Measurements with equal histories use the same contraction.
            // Partition shot indices in place while retaining original output order.
            for slot in group.clone() {
                let index = rows[slot] * width + wire;
                let bit = u8::from(draws[index] >= threshold);
                output[index] = bit;
                if bit == 0 {
                    rows.swap(slot, split);
                    split += 1;
                }
            }
            for (range, weight, branch) in [
                (group.start..split, zero, &branches[..site.right]),
                (split..group.end, one, &branches[site.right..]),
            ] {
                if !range.is_empty() && wire + 1 < width && site.right > 1 {
                    let scale = weight.sqrt();
                    next.extend(branch.iter().map(|&[a, b]| [a / scale, b / scale]));
                    children.push(range);
                }
            }
        }
        if site.right == 1 && wire + 1 < width {
            // A unit bond leaves only a scalar phase from the measured prefix.
            // The next segment has the same probabilities for every shot.
            children.push(0..rows.len());
            next.push([1.0, 0.0]);
        }
        std::mem::swap(&mut prefixes, &mut next);
        std::mem::swap(&mut groups, &mut children);
        next.clear();
        children.clear();
    }
    Ok(())
}

unsafe fn sample(input: &Input, output: *mut u8) -> Result<usize, i32> {
    let width = input.sites;
    if width == 0 || input.shots == 0 {
        return Err(1);
    }
    let samples = width.checked_mul(input.shots).ok_or(1)?;
    let (bonds, tensors, draws, output) = unsafe {
        (
            buffer(input.bonds, width.checked_add(1).ok_or(1)?).ok_or(1)?,
            buffer(input.tensors, input.amplitudes).ok_or(1)?,
            buffer(input.draws, samples).ok_or(1)?,
            buffer_mut(output, samples).ok_or(1)?,
        )
    };
    if bonds[0] != 1 || bonds.contains(&0) {
        return Err(1);
    }
    let mut sites = Vec::with_capacity(width);
    let mut offset = 0usize;
    for pair in bonds.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        let count = left
            .checked_mul(right)
            .and_then(|n| n.checked_mul(2))
            .ok_or(1)?;
        let end = offset.checked_add(count).ok_or(1)?;
        sites.push(Site {
            left,
            right,
            values: tensors.get(offset..end).ok_or(1)?,
        });
        offset = end;
    }
    if offset != tensors.len() {
        return Err(1);
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = if input.workers == 0 {
        available
    } else {
        input.workers.min(available)
    };
    let workers = workers.min(input.shots.div_ceil((32768 / width).max(16)));
    if workers == 1 {
        draw(&sites, draws, output)?;
        return Ok(1);
    }
    let chunk = input.shots.div_ceil(workers) * width;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (draws, output) in draws.chunks(chunk).zip(output.chunks_mut(chunk)) {
            let sites = &sites;
            let handle = thread::Builder::new()
                .spawn_scoped(scope, move || draw(sites, draws, output))
                .map_err(|_| 4)?;
            handles.push(handle);
        }
        let count = handles.len();
        for handle in handles {
            handle.join().map_err(|_| 4)??;
        }
        Ok(count)
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_sample_mps(input: *const Input, output: *mut u8) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() {
            return -1;
        }
        match unsafe { sample(&*input, output) } {
            Ok(workers) => i32::try_from(workers).unwrap_or(i32::MAX),
            Err(status) => -status,
        }
    })
}
