//! Signed continuous-time jumps on one precomputed reachable Pauli orbit.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    thread,
};

use crate::ffi::buffer;

#[repr(C)]
pub struct Input {
    row_count: usize,
    edge_count: usize,
    offsets: *const usize,
    targets: *const usize,
    signs: *const i8,
    cumulative: *const f64,
    potential: *const f64,
    moments: *const f64,
    time: f64,
    log_bound: f64,
    samples: u64,
    max_jumps: u64,
    seed: u64,
    workers: usize,
}

#[derive(Debug)]
#[repr(C)]
pub struct Estimate {
    mean: f64,
    standard_error: f64,
    jumps: u64,
    workers: usize,
}

#[derive(Debug, PartialEq)]
#[repr(i32)]
enum Error {
    BadInput = 1,
    JumpLimit = 2,
    NonFinite = 3,
    Worker = 4,
}

#[derive(Clone, Copy, Default)]
struct Moments {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, score: f64) {
        self.count += 1;
        let difference = score - self.mean;
        self.mean += difference / self.count as f64;
        self.m2 += difference * (score - self.mean);
    }

    fn merge(&mut self, other: Self) {
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        let fraction = other.count as f64 / total as f64;
        self.mean += delta * fraction;
        self.m2 += other.m2 + delta * delta * self.count as f64 * fraction;
        self.count = total;
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        // SplitMix64, by Steele, Lea, and Flood. The midpoint of each 52-bit
        // cell is strictly between zero and one, including the endpoint cells.
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
        word ^= word >> 31;
        ((word >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
    }
}

struct Orbit<'a> {
    offsets: &'a [usize],
    targets: &'a [usize],
    signs: &'a [i8],
    cumulative: &'a [f64],
    potential: &'a [f64],
    moments: &'a [f64],
}

struct Simulation {
    time: f64,
    log_bound: f64,
    seed: u64,
}

impl Orbit<'_> {
    fn validate(&self) -> Result<(), Error> {
        let rows = self.potential.len();
        if rows == 0
            || self.offsets.first() != Some(&0)
            || self.offsets.last() != Some(&self.targets.len())
            || self.offsets.len() != rows + 1
            || self.offsets.windows(2).any(|pair| pair[0] > pair[1])
            || self.targets.len() != self.signs.len()
            || self.targets.len() != self.cumulative.len()
            || self.targets.iter().any(|&target| target >= rows)
            || self.signs.iter().any(|&sign| sign != 1 && sign != -1)
            || self.moments.len() != rows
            || self
                .moments
                .iter()
                .any(|&x| !x.is_finite() || x.abs() > 1.0)
            || self.potential.iter().any(|&x| !x.is_finite() || x < 0.0)
        {
            return Err(Error::BadInput);
        }
        for row in self.offsets.windows(2) {
            let rates = &self.cumulative[row[0]..row[1]];
            if rates.iter().any(|&r| !r.is_finite() || r <= 0.0)
                || rates.windows(2).any(|r| r[0] > r[1])
            {
                return Err(Error::BadInput);
            }
        }
        Ok(())
    }

    fn run(&self, input: &Input) -> Result<Estimate, Error> {
        self.validate()?;
        if input.samples < 2
            || input.max_jumps == 0
            || !input.time.is_finite()
            || input.time < 0.0
            || !input.log_bound.is_finite()
            || input.log_bound < 0.0
        {
            return Err(Error::BadInput);
        }
        if self.offsets[1] == 0 {
            let mean = (input.time * self.potential[0] - input.log_bound).exp() * self.moments[0];
            if !mean.is_finite() {
                return Err(Error::NonFinite);
            }
            return Ok(Estimate {
                mean,
                standard_error: 0.0,
                jumps: 0,
                workers: 1,
            });
        }

        // Logical shards and their reduction order do not depend on CPU count.
        // Bounding their number keeps memory independent of the shot count.
        let max_intensity = self
            .offsets
            .windows(2)
            .filter(|row| row[0] < row[1])
            .map(|row| self.cumulative[row[1] - 1])
            .fold(0.0, f64::max);
        let per_shard = (4096.0 / (1.0 + max_intensity * input.time)).max(1.0) as u64;
        let shards = input.samples.div_ceil(per_shard).min(256) as usize;
        let available = thread::available_parallelism().map_or(1, usize::from);
        let workers = if input.workers == 0 {
            available
        } else {
            input.workers
        }
        .min(shards);
        let mut results = vec![Moments::default(); shards];
        let remaining = AtomicU64::new(input.max_jumps);
        let samples = input.samples;
        let simulation = Simulation {
            time: input.time,
            log_bound: input.log_bound,
            seed: input.seed,
        };
        let run_group = |block: &mut [Moments], first: usize| {
            for (index, output) in (first..).zip(block) {
                let count =
                    samples / shards as u64 + u64::from((index as u64) < samples % shards as u64);
                *output = self.sample(&simulation, index as u64, count, &remaining)?;
            }
            Ok(())
        };
        if workers == 1 {
            run_group(&mut results, 0)?;
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                let mut rest = results.as_mut_slice();
                let mut first = 0;
                for worker in 0..workers {
                    let size = shards / workers + usize::from(worker < shards % workers);
                    let (block, tail) = rest.split_at_mut(size);
                    rest = tail;
                    let handle = thread::Builder::new()
                        .spawn_scoped(scope, move || run_group(block, first))
                        .map_err(|_| Error::Worker)?;
                    handles.push(handle);
                    first += size;
                }
                for handle in handles {
                    handle.join().map_err(|_| Error::Worker)??;
                }
                Ok(())
            })?;
        }
        let mut stats = Moments::default();
        for batch in results {
            stats.merge(batch);
        }
        let standard_error =
            (stats.m2.max(0.0) / (input.samples - 1) as f64 / input.samples as f64).sqrt();
        if !stats.mean.is_finite() || !stats.m2.is_finite() || !standard_error.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Estimate {
            mean: stats.mean,
            standard_error,
            jumps: input.max_jumps - remaining.into_inner(),
            workers,
        })
    }

    fn sample(
        &self,
        input: &Simulation,
        shard: u64,
        count: u64,
        budget: &AtomicU64,
    ) -> Result<Moments, Error> {
        let mut rng = SplitMix64(input.seed ^ shard.wrapping_mul(0xd2b74407b1ce6e93));
        let mut stats = Moments::default();
        let mut jumps = 0;
        // Charge the shared budget in batches to keep the trajectory loop free
        // of contended atomics. Results are discarded on any budget failure.
        let charge = |used| {
            budget
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                    left.checked_sub(used)
                })
                .map_err(|_| Error::JumpLimit)?;
            Ok(())
        };
        let mut window = budget.load(Ordering::Relaxed).clamp(1, 256);
        for _ in 0..count {
            let mut state = 0;
            let mut sign = 1.0;
            let mut remaining = input.time;
            let mut log_weight = 0.0;
            while remaining > 0.0 {
                let start = self.offsets[state];
                let end = self.offsets[state + 1];
                if start == end {
                    log_weight += remaining * self.potential[state];
                    break;
                }
                let total = self.cumulative[end - 1];
                let wait = -rng.uniform().ln() / total;
                log_weight += self.potential[state] * wait.min(remaining);
                if wait >= remaining {
                    break;
                }
                jumps += 1;
                if jumps == window {
                    charge(jumps)?;
                    jumps = 0;
                    window = budget.load(Ordering::Relaxed).clamp(1, 256);
                }
                remaining -= wait;
                let draw = rng.uniform() * total;
                let edge = start + self.cumulative[start..end].partition_point(|&r| r <= draw);
                let edge = edge.min(end - 1);
                sign *= f64::from(self.signs[edge]);
                state = self.targets[edge];
            }
            let score = sign * (log_weight - input.log_bound).exp() * self.moments[state];
            stats.add(score);
        }
        if jumps > 0 {
            charge(jumps)?;
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{mem::MaybeUninit, ptr};

    fn input() -> Input {
        Input {
            row_count: 1,
            edge_count: 0,
            offsets: ptr::null(),
            targets: ptr::null(),
            signs: ptr::null(),
            cumulative: ptr::null(),
            potential: ptr::null(),
            moments: ptr::null(),
            time: 1.3,
            log_bound: 0.0,
            samples: 20_000,
            max_jumps: 100_000,
            seed: 613,
            workers: 1,
        }
    }

    #[test]
    fn signed_self_jumps_match_exponential_decay() {
        let rate = 0.4;
        let orbit = Orbit {
            offsets: &[0, 1],
            targets: &[0],
            signs: &[-1],
            cumulative: &[rate],
            potential: &[0.0],
            moments: &[1.0],
        };
        let mut job = input();
        let result = orbit.run(&job).unwrap();
        let expected = (-2.0 * rate * job.time).exp();
        assert!((result.mean - expected).abs() < 5.0 * result.standard_error);
        assert!(result.jumps > 0);
        job.workers = 4;
        let parallel = orbit.run(&job).unwrap();
        assert_eq!(parallel.workers, 4);
        assert_eq!(parallel.mean, result.mean);
        assert_eq!(parallel.standard_error, result.standard_error);
        assert_eq!(parallel.jumps, result.jumps);
        job.max_jumps = 1;
        assert_eq!(orbit.run(&job).unwrap_err(), Error::JumpLimit);
    }

    #[test]
    fn ffi_supports_empty_transition_arrays_and_validates_offsets() {
        let offsets = [0, 0];
        let potential = [0.0];
        let moments = [-0.25];
        let mut job = input();
        job.offsets = offsets.as_ptr();
        job.potential = potential.as_ptr();
        job.moments = moments.as_ptr();
        let mut result = MaybeUninit::<Estimate>::uninit();
        assert_eq!(
            unsafe { openqml_lindblad_estimate(&job, result.as_mut_ptr()) },
            0
        );
        let result = unsafe { result.assume_init() };
        assert_eq!(result.mean, -0.25);
        assert_eq!(result.standard_error, 0.0);
        assert_eq!(result.jumps, 0);

        let invalid_offsets = [1, 0];
        job.offsets = invalid_offsets.as_ptr();
        let mut result = MaybeUninit::<Estimate>::uninit();
        assert_eq!(
            unsafe { openqml_lindblad_estimate(&job, result.as_mut_ptr()) },
            Error::BadInput as i32,
        );
    }
}

/// Borrow contiguous arrays for the duration of a single host call.
///
/// # Safety
/// Input and output must point to the declared C structs. Each counted input
/// array must be allocated, aligned, initialized and immutable during the call.
#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_estimate(
    input: *const Input,
    output: *mut Estimate,
) -> i32 {
    if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
        return Error::BadInput as i32;
    }
    let input = unsafe { &*input };
    let result = (|| {
        let offsets = input.row_count.checked_add(1).ok_or(Error::BadInput)?;
        let orbit = unsafe {
            Orbit {
                offsets: buffer(input.offsets, offsets).ok_or(Error::BadInput)?,
                targets: buffer(input.targets, input.edge_count).ok_or(Error::BadInput)?,
                signs: buffer(input.signs, input.edge_count).ok_or(Error::BadInput)?,
                cumulative: buffer(input.cumulative, input.edge_count).ok_or(Error::BadInput)?,
                potential: buffer(input.potential, input.row_count).ok_or(Error::BadInput)?,
                moments: buffer(input.moments, input.row_count).ok_or(Error::BadInput)?,
            }
        };
        orbit.run(input)
    })();
    match result {
        Ok(estimate) => {
            unsafe { output.write(estimate) };
            0
        }
        Err(error) => error as i32,
    }
}
