//! Signed continuous-time jumps on one precomputed reachable Pauli orbit.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        OnceLock,
    },
    thread,
};

use crate::ffi::buffer;

mod orbit;
use orbit::Orbit;

#[repr(C)]
pub struct Input {
    moments: *const f64,
    moment_count: usize,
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
    OrbitLimit = 5,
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

struct Simulation {
    time: f64,
    log_bound: f64,
    seed: u64,
}

impl Orbit {
    fn run(&self, input: &Input, moments: &[f64]) -> Result<Estimate, Error> {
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
            let mean = (input.time * self.potential[0] - input.log_bound).exp() * moments[0];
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
        // Scheduling and the number of cores do not affect the seed of a shard
        // or the order of the final reduction.
        let per_shard = (4096.0 / (1.0 + self.max_intensity * input.time)).max(1.0) as u64;
        let shards = input.samples.div_ceil(per_shard).min(256) as usize;
        let available = thread::available_parallelism().map_or(1, usize::from);
        let workers = if input.workers == 0 {
            available
        } else {
            input.workers
        }
        .min(shards);
        let remaining = AtomicU64::new(input.max_jumps);
        let samples = input.samples;
        let simulation = Simulation {
            time: input.time,
            log_bound: input.log_bound,
            seed: input.seed,
        };
        let sample_shard = |index: usize| {
            let count =
                samples / shards as u64 + u64::from((index as u64) < samples % shards as u64);
            self.sample(&simulation, moments, index as u64, count, &remaining)
        };
        let mut stats = Moments::default();
        if workers == 1 {
            for index in 0..shards {
                stats.merge(sample_shard(index)?);
            }
        } else {
            let cursor = AtomicUsize::new(0);
            let stopped = AtomicBool::new(false);
            let results: Vec<_> = (0..shards).map(|_| OnceLock::new()).collect();
            let worker = || {
                while !stopped.load(Ordering::Relaxed) {
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(result) = results.get(index) else {
                        break;
                    };
                    match sample_shard(index) {
                        Ok(stats) => result.set(stats).map_err(|_| Error::Worker)?,
                        Err(error) => {
                            stopped.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                }
                Ok(())
            };
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers - 1);
                for _ in 1..workers {
                    handles.push(
                        thread::Builder::new()
                            .spawn_scoped(scope, worker)
                            .map_err(|_| Error::Worker)?,
                    );
                }
                let mut outcome = worker();
                for handle in handles {
                    outcome = outcome.and(handle.join().map_err(|_| Error::Worker)?);
                }
                outcome
            })?;
            for batch in results {
                stats.merge(batch.into_inner().ok_or(Error::Worker)?);
            }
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
        moments: &[f64],
        shard: u64,
        count: u64,
        budget: &AtomicU64,
    ) -> Result<Moments, Error> {
        let mut rng = SplitMix64(input.seed ^ shard.wrapping_mul(0xd2b74407b1ce6e93));
        let mut stats = Moments::default();
        let mut jumps = 0;
        let weighted = input.log_bound != 0.0 || self.growth != 0.0;
        // Charge in batches to keep contended atomics out of individual jumps.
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
                let edge = self.edge(state, rng.uniform(), total);
                sign *= f64::from(self.signs[edge]);
                state = self.targets[edge];
            }
            let weight = if weighted {
                (log_weight - input.log_bound).exp()
            } else {
                1.0
            };
            stats.add(sign * weight * moments[state]);
        }
        if jumps > 0 {
            charge(jumps)?;
        }
        Ok(stats)
    }
}

/// Sample an immutable orbit. The caller keeps the handle and input array live.
#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_estimate(
    orbit: *const Orbit,
    input: *const Input,
    output: *mut Estimate,
) -> i32 {
    if orbit.is_null()
        || !orbit.is_aligned()
        || input.is_null()
        || !input.is_aligned()
        || output.is_null()
        || !output.is_aligned()
    {
        return Error::BadInput as i32;
    }
    let (orbit, input) = unsafe { (&*orbit, &*input) };
    let moments = if input.moment_count == 0 {
        &orbit.moments
    } else if input.moment_count == orbit.rows() {
        let Some(moments) = (unsafe { buffer(input.moments, input.moment_count) }) else {
            return Error::BadInput as i32;
        };
        if moments.iter().any(|x| !x.is_finite() || x.abs() > 1.0) {
            return Error::BadInput as i32;
        }
        moments
    } else {
        return Error::BadInput as i32;
    };
    match orbit.run(input, moments) {
        Ok(estimate) => {
            unsafe {
                output.write(estimate);
            }
            0
        }
        Err(error) => error as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn signed_jumps_are_reproducible_across_workers_and_checked_against_the_budget() {
        let rate = 0.4;
        let mut decay = [0.0; 256];
        decay[2] = 2.0 * rate;
        let orbit = orbit::compile(&[], &[], &decay, &[0, 1], 1).unwrap();
        let mut job = Input {
            moments: ptr::null(),
            moment_count: 0,
            time: 1.3,
            log_bound: 0.0,
            samples: 20_000,
            max_jumps: 100_000,
            seed: 613,
            workers: 1,
        };
        let result = orbit.run(&job, &orbit.moments).unwrap();
        let expected = (-2.0 * rate * job.time).exp();
        assert!((result.mean - expected).abs() < 5.0 * result.standard_error);
        assert!(result.jumps > 0);
        job.workers = 4;
        let parallel = orbit.run(&job, &orbit.moments).unwrap();
        assert_eq!(parallel.workers, 4);
        assert_eq!(parallel.mean, result.mean);
        assert_eq!(parallel.standard_error, result.standard_error);
        assert_eq!(parallel.jumps, result.jumps);
        job.max_jumps = 1;
        assert_eq!(
            orbit.run(&job, &orbit.moments).unwrap_err(),
            Error::JumpLimit
        );
    }
}
