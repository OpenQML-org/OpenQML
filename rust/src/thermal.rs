//! Independent pairs of randomized exponential features on sparse Pauli walks.

use std::thread;

use crate::{
    ffi::{buffer, filled, reserved},
    pauli_words::{fingerprint, WordArena},
    random::SplitMix64,
};

#[repr(C)]
pub struct Input {
    words: *const u64,
    cdf: *const f64,
    factors: *const f64,
    terms: usize,
    width: usize,
    entries: usize,
    samples: u64,
    seed: u64,
    workers: usize,
    stop: f64,
}

#[repr(C)]
pub struct Output {
    mean: f64,
    standard_error: f64,
    workers: usize,
}

#[derive(Default)]
struct Moments {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, score: f64) -> Result<(), i32> {
        self.count += 1;
        let delta = score - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (score - self.mean);
        if !self.mean.is_finite() || !self.m2.is_finite() {
            return Err(3);
        }
        Ok(())
    }

    fn merge(&mut self, other: Self) -> Result<(), i32> {
        if self.count == 0 {
            *self = other;
            return Ok(());
        }
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        let fraction = other.count as f64 / total as f64;
        self.mean += delta * fraction;
        self.m2 += other.m2 + delta * delta * self.count as f64 * fraction;
        self.count = total;
        if !self.mean.is_finite() || !self.m2.is_finite() {
            return Err(3);
        }
        Ok(())
    }
}

struct Feature {
    arena: WordArena,
    values: Vec<[f64; 2]>,
}

impl Feature {
    fn new(blocks: usize) -> Result<Self, i32> {
        Ok(Self {
            arena: WordArena::new(blocks, 1).ok_or(2)?,
            values: reserved(1).ok_or(2)?,
        })
    }

    fn add(&mut self, state: &[u64], value: [f64; 2], limit: usize) -> Result<(), i32> {
        let hash = fingerprint(state);
        let index = match self.arena.find(state, hash) {
            Some(i) => i,
            None => {
                if self.arena.len() >= limit {
                    return Err(2);
                }
                self.values.try_reserve(1).map_err(|_| 2)?;
                let i = self.arena.push(state, hash).ok_or(2)?;
                self.values.push([0.0, 0.0]);
                i
            }
        };
        let dst = &mut self.values[index];
        dst[0] += value[0];
        dst[1] += value[1];
        if !dst[0].is_finite() || !dst[1].is_finite() {
            return Err(3);
        }
        Ok(())
    }

    fn overlap(&self, other: &Self) -> Result<f64, i32> {
        let mut score = 0.0;
        for (i, &[re, im]) in self.values.iter().enumerate() {
            if let Some(j) = other.arena.find(self.arena.word(i), self.arena.hash_at(i)) {
                let [r, v] = other.values[j];
                score += re * r + im * v;
            }
        }
        if !score.is_finite() {
            return Err(3);
        }
        Ok(score)
    }
}

struct Walk<'a> {
    words: &'a [u64],
    cdf: &'a [f64],
    factors: &'a [f64],
    blocks: usize,
    tail_mask: u64,
    stop: f64,
    seed: u64,
}

impl Walk<'_> {
    fn feature(
        &self,
        feature: &mut Feature,
        state: &mut [u64],
        limit: usize,
        rng: &mut SplitMix64,
    ) -> Result<(), i32> {
        feature.arena.clear();
        feature.values.clear();
        let mut weight = [1.0, 0.0];
        feature.add(state, weight, limit)?;
        let mut step = 0.0;
        while rng.uniform() >= self.stop {
            step += 1.0;
            // Draw once: partition_point may call its predicate repeatedly.
            let draw = rng.uniform();
            let term = self.cdf.partition_point(|&p| p <= draw);
            let start = term * self.blocks * 2;
            let word = &self.words[start..start + self.blocks * 2];
            let mut phase = 0u32;
            for (bits, pair) in state.iter_mut().zip(word.chunks_exact(2)) {
                phase = phase.wrapping_add((pair[0] & pair[1]).count_ones());
                phase = phase.wrapping_add(2 * (*bits & pair[1]).count_ones());
                *bits ^= pair[0];
            }
            let f = self.factors[term] / step;
            let [re, im] = weight;
            weight = match phase & 3 {
                0 => [f * re, f * im],
                1 => [-f * im, f * re],
                2 => [-f * re, -f * im],
                _ => [f * im, -f * re],
            };
            feature.add(state, weight, limit)?;
        }
        Ok(())
    }

    fn run(&self, start: u64, count: u64, entries: usize) -> Result<Moments, i32> {
        let mut first = Feature::new(self.blocks)?;
        let mut second = Feature::new(self.blocks)?;
        let mut state = filled(self.blocks, 0_u64).ok_or(2)?;
        let mut initial = filled(self.blocks, 0_u64).ok_or(2)?;
        let mut moments = Moments::default();
        // One fixed stream per draw, independent of worker scheduling.
        for i in start..start + count {
            let mut rng = SplitMix64(self.seed.wrapping_add(i.wrapping_mul(0xd6e8feb86659fd93)));
            for word in &mut initial {
                *word = rng.next_word();
            }
            initial[self.blocks - 1] &= self.tail_mask;
            state.copy_from_slice(&initial);
            self.feature(&mut first, &mut state, entries / 2, &mut rng)?;
            state.copy_from_slice(&initial);
            self.feature(&mut second, &mut state, entries / 2, &mut rng)?;
            moments.add(first.overlap(&second)?)?;
        }
        Ok(moments)
    }
}

unsafe fn estimate(input: &Input) -> Result<Output, i32> {
    if input.width == 0
        || input.terms == 0
        || input.samples == 0
        || input.entries < 2
        || !(0.0 < input.stop && input.stop < 1.0)
    {
        return Err(1);
    }
    let blocks = input.width.div_ceil(64);
    let length = blocks
        .checked_mul(2)
        .and_then(|v| v.checked_mul(input.terms))
        .ok_or(1)?;
    let words = unsafe { buffer(input.words, length) }.ok_or(1)?;
    let cdf = unsafe { buffer(input.cdf, input.terms) }.ok_or(1)?;
    let factors = unsafe { buffer(input.factors, input.terms) }.ok_or(1)?;
    if cdf.last() != Some(&1.0)
        || cdf[0] <= 0.0
        || cdf.iter().any(|p| !p.is_finite())
        || cdf.windows(2).any(|p| p[0] >= p[1])
        || factors.iter().any(|p| !p.is_finite())
    {
        return Err(1);
    }
    let tail = input.width % 64;
    let tail_mask = if tail == 0 {
        u64::MAX
    } else {
        (1 << tail) - 1
    };
    if words
        .chunks_exact(2 * blocks)
        .any(|w| (w[2 * blocks - 2] | w[2 * blocks - 1]) & !tail_mask != 0)
    {
        return Err(1);
    }
    let job = Walk {
        words,
        cdf,
        factors,
        blocks,
        tail_mask,
        stop: input.stop,
        seed: input.seed,
    };
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = if input.workers == 0 {
        available
    } else {
        input.workers.min(available)
    }
    .min(usize::try_from(input.samples).unwrap_or(usize::MAX))
    .min(input.entries / 2);
    let samples = input.samples;
    let entry_limit = input.entries;
    let result = thread::scope(|scope| {
        let mut handles = reserved(workers).ok_or(2)?;
        let per_worker = samples / workers as u64;
        let remainder = samples % workers as u64;
        let mut start = 0;
        for i in 0..workers {
            let count = per_worker + u64::from((i as u64) < remainder);
            let begin = start;
            start += count;
            let entries = entry_limit / workers;
            let job = &job;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || job.run(begin, count, entries))
                    .map_err(|_| 4)?,
            );
        }
        let mut moments = Moments::default();
        for handle in handles {
            moments.merge(handle.join().map_err(|_| 4)??)?;
        }
        Ok::<_, i32>(moments)
    })?;
    Ok(Output {
        mean: result.mean,
        standard_error: if result.count > 1 {
            (result.m2.max(0.0) / (result.count - 1) as f64 / result.count as f64).sqrt()
        } else {
            0.0
        },
        workers,
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_thermal_partition(input: *const Input, output: *mut Output) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
            return 1;
        }
        match unsafe { estimate(&*input) } {
            Ok(result) => {
                unsafe { output.write(result) };
                0
            }
            Err(status) => status,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noncommuting_multiword_walk_has_correct_mean() {
        // X and Y on a remote wire; both terms anticommute. The declared width
        // crosses a machine-word boundary but the trace is analytic.
        let words = [0, 0, 1, 0, 0, 0, 1, 1];
        let cdf = [0.5, 1.0];
        let factors = [-0.8, -0.8];
        let input = Input {
            words: words.as_ptr(),
            cdf: cdf.as_ptr(),
            factors: factors.as_ptr(),
            terms: 2,
            width: 65,
            entries: 100_000,
            samples: 50_000,
            seed: 17,
            workers: 2,
            stop: 0.5,
        };
        let out = unsafe { estimate(&input) }.expect("thermal walk must complete");
        let exact = (0.4_f64 * 2.0_f64.sqrt()).cosh();
        assert!((out.mean - exact).abs() < 7.0 * out.standard_error);
    }
}
