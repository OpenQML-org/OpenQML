//! Packed affine support of commuting stabilizer measurements.

use std::thread;

use crate::ffi::{buffer, buffer_mut};

#[repr(C)]
pub struct Reduction {
    x: *mut u64,
    z: *mut u64,
    signs: *const u8,
    masks: *mut u64,
    offsets: *mut u8,
    rows: usize,
    words: usize,
}

fn reduce(
    x: &mut [u64],
    z: &mut [u64],
    signs: &[u8],
    masks: &mut [u64],
    offsets: &mut [u8],
    words: usize,
) -> usize {
    let stride = signs.len().div_ceil(64);
    let mut phases: Vec<u8> = x
        .chunks_exact(words)
        .zip(z.chunks_exact(words))
        .zip(signs)
        .map(|((x, z), &sign)| {
            x.iter().zip(z).fold(sign << 1, |phase, (x, z)| {
                (phase + ((x & z).count_ones() & 3) as u8) & 3
            })
        })
        .collect();
    let mut rank = 0;
    for (row, offset) in offsets.iter_mut().enumerate() {
        let end = (row + 1) * words;
        let (x_head, x_tail) = x.split_at_mut(end);
        let xi = &x_head[end - words..];
        let Some((leading, &pivot)) = xi.iter().enumerate().find(|(_, v)| **v != 0) else {
            *offset = phases[row] >> 1;
            continue;
        };
        *offset = 0;
        let lead_mask = 1_u64 << pivot.trailing_zeros();
        let word = rank / 64;
        let bit = 1_u64 << (rank % 64);
        masks[row * stride + word] ^= bit;
        rank += 1;
        let (z_head, z_tail) = z.split_at_mut(end);
        let zi = &z_head[end - words..];
        let phase = phases[row];
        for (j, (xj, zj)) in x_tail
            .chunks_exact_mut(words)
            .zip(z_tail.chunks_exact_mut(words))
            .enumerate()
        {
            if xj[leading] & lead_mask == 0 {
                continue;
            }
            let mut cross = 0;
            for ((xj, zj), (&xi, &zi)) in xj.iter_mut().zip(zj).zip(xi.iter().zip(zi)) {
                cross ^= *zj & xi;
                *xj ^= xi;
                *zj ^= zi;
            }
            let j = row + j + 1;
            phases[j] = (phases[j] + phase + 2 * (cross.count_ones() & 1) as u8) & 3;
            masks[j * stride + word] ^= bit;
        }
    }
    rank
}

unsafe fn run_reduction(input: &Reduction) -> Option<usize> {
    if input.rows == 0 || input.words == 0 {
        return None;
    }
    let size = input.rows.checked_mul(input.words)?;
    let stride = input.rows.div_ceil(64);
    let (x, z, signs, masks, offsets) = unsafe {
        (
            buffer_mut(input.x, size)?,
            buffer_mut(input.z, size)?,
            buffer(input.signs, input.rows)?,
            buffer_mut(input.masks, input.rows.checked_mul(stride)?)?,
            buffer_mut(input.offsets, input.rows)?,
        )
    };
    if signs.iter().any(|&bit| bit > 1) {
        return None;
    }
    masks.fill(0);
    Some(reduce(x, z, signs, masks, offsets, input.words))
}

#[no_mangle]
pub unsafe extern "C" fn openqml_stabilizer_affine(input: *const Reduction) -> usize {
    crate::ffi::catch_panic(usize::MAX - 1, || {
        if input.is_null() || !input.is_aligned() {
            return usize::MAX;
        }
        unsafe { run_reduction(&*input) }.unwrap_or(usize::MAX)
    })
}

#[repr(C)]
pub struct Sampling {
    masks: *const u64,
    offsets: *const u8,
    random: *const u64,
    width: usize,
    rank: usize,
    shots: usize,
    workers: usize,
}

struct Affine<'a> {
    masks: &'a [u64],
    offsets: &'a [u8],
    random: &'a [u64],
    rank: usize,
    tiles: usize,
}

impl Affine<'_> {
    fn draw(&self, start: usize, output: &mut [u8]) {
        let width = self.offsets.len();
        let stride = self.rank.div_ceil(64);
        let mut words = vec![0; width];
        let mut table = [0; 256];
        for (tile, output) in output.chunks_mut(64 * width).enumerate() {
            for (word, &offset) in words.iter_mut().zip(self.offsets) {
                *word = if offset == 0 { 0 } else { u64::MAX };
            }
            for byte in 0..self.rank.div_ceil(8) {
                let base = 8 * byte;
                let count = (self.rank - base).min(8);
                for j in 0..count {
                    let step = 1 << j;
                    let value = self.random[(base + j) * self.tiles + start + tile];
                    for mask in 0..step {
                        table[mask + step] = table[mask] ^ value;
                    }
                }
                let source = byte / 8;
                let shift = (byte % 8) * 8;
                let mask = (1 << count) - 1;
                for (row, value) in self.masks.chunks_exact(stride).zip(&mut words) {
                    *value ^= table[((row[source] >> shift) as usize) & mask];
                }
            }
            for (shot, bytes) in output.chunks_exact_mut(width).enumerate() {
                for (ch, &word) in bytes.iter_mut().zip(&words) {
                    *ch = b'0' + ((word >> shot) & 1) as u8;
                }
            }
        }
    }
}

unsafe fn run_sampling(input: &Sampling, output: *mut u8) -> Result<(), i32> {
    let width = input.width;
    if width == 0 || input.rank == 0 || input.shots == 0 {
        return Err(1);
    }
    let tiles = input.shots.div_ceil(64);
    let stride = input.rank.div_ceil(64);
    let (masks, offsets, random, output) = unsafe {
        (
            buffer(input.masks, width.checked_mul(stride).ok_or(1)?).ok_or(1)?,
            buffer(input.offsets, width).ok_or(1)?,
            buffer(input.random, input.rank.checked_mul(tiles).ok_or(1)?).ok_or(1)?,
            buffer_mut(output, input.shots.checked_mul(width).ok_or(1)?).ok_or(1)?,
        )
    };
    if offsets.iter().any(|&bit| bit > 1) || width > usize::MAX / 64 {
        return Err(1);
    }
    let program = Affine {
        masks,
        offsets,
        random,
        rank: input.rank,
        tiles,
    };
    let available = thread::available_parallelism().map_or(1, usize::from);
    let requested = if input.workers == 0 {
        available
    } else {
        input.workers.min(available)
    };
    let tile_work = width.saturating_mul(64 + input.rank.div_ceil(8));
    let workers = requested.min(tiles.div_ceil(32_768_usize.div_ceil(tile_work).max(2)));
    if workers <= 1 {
        program.draw(0, output);
        return Ok(());
    }
    let chunk = tiles.div_ceil(workers);
    let size = chunk.checked_mul(64 * width).ok_or(1)?;
    thread::scope(|scope| {
        for (part, output) in output.chunks_mut(size).enumerate() {
            let program = &program;
            thread::Builder::new()
                .spawn_scoped(scope, move || program.draw(part * chunk, output))
                .map_err(|_| 2)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_stabilizer_draw(input: *const Sampling, output: *mut u8) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() {
            return 1;
        }
        match unsafe { run_sampling(&*input, output) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}
