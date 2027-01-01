//! Bounded sparse Heisenberg propagation with deterministic error certificates.

use std::thread;

use crate::{
    ffi::{buffer, buffer_mut, filled, reserved},
    pauli_state::{Gate, Loss, StateError, Support},
    pauli_words::{anticommutes, digit, fingerprint, xor_digits},
};

#[repr(C)]
pub struct Input {
    words: *const u64,
    coefficients: *const f64,
    observables: *const usize,
    gates: *const Gate,
    angles: *const f64,
    steps: *const usize,
    term_count: usize,
    observable_count: usize,
    gate_count: usize,
    step_count: usize,
    blocks: usize,
    max_terms: usize,
    max_weight: usize,
    capacity: usize,
    scratch_slots: usize,
    tau: f64,
    noise: f64,
    overlap: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Estimate {
    expectation: f64,
    hs: f64,
    op: f64,
    deficit: f64,
    peak: usize,
    terms: usize,
    dropped: usize,
}

impl Estimate {
    fn record(&mut self, lost: Loss) {
        self.hs += lost.l2;
        self.op += lost.l1;
        self.deficit = self.deficit.hypot(lost.l2);
        self.dropped += lost.dropped;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
enum Error {
    Input = 1,
    Capacity = 2,
    NonFinite = 3,
    Workers = 4,
}

impl From<StateError> for Error {
    fn from(error: StateError) -> Self {
        match error {
            StateError::Input => Self::Input,
            StateError::Support => Self::Capacity,
            StateError::NonFinite => Self::NonFinite,
        }
    }
}

struct Program<'a> {
    words: &'a [u64],
    coefficients: &'a [f64],
    observables: &'a [usize],
    gates: &'a [Gate],
    factors: Vec<(f64, f64)>,
    steps: &'a [usize],
    stride: usize,
    max_terms: usize,
    max_weight: usize,
    tau: f64,
    noise: f64,
    overlap: bool,
}

struct Scratch {
    support: Support,
    live: Vec<u64>,
}

impl Scratch {
    fn new(stride: usize, capacity: usize) -> Result<Self, Error> {
        Ok(Self {
            support: Support::new(stride, capacity.min(64))?,
            live: filled(stride, 0).ok_or(Error::Capacity)?,
        })
    }

    fn load(
        &mut self,
        program: &Program,
        terms: std::ops::Range<usize>,
        capacity: usize,
    ) -> Result<(), Error> {
        self.support.clear();
        self.live.fill(0);
        for term in terms {
            self.support
                .add(program.word(term), program.coefficients[term], capacity)?;
        }
        Ok(())
    }

    fn active(&mut self, wires: &[usize]) -> bool {
        if wires.iter().all(|&wire| digit(&self.live, wire) == 0) {
            return false;
        }
        for &wire in wires {
            if digit(&self.live, wire) == 0 {
                xor_digits(&mut self.live, &[wire], &[1]);
            }
        }
        true
    }

    fn collect_live(&mut self) {
        for index in 0..self.support.words.len() {
            for (mask, &block) in self.live.iter_mut().zip(self.support.words.word(index)) {
                *mask |= block;
            }
        }
    }

    fn apply(
        &mut self,
        gates: &[Gate],
        factors: &[(f64, f64)],
        capacity: usize,
    ) -> Result<bool, Error> {
        let mut rotated = false;
        for (gate, &(sine, cosine)) in gates.iter().zip(factors) {
            if gate.axis == 0 {
                self.support.clifford(gate, &gate.table);
            } else if sine != 0.0 || cosine != 1.0 {
                self.support.forward(gate, sine, cosine, capacity)?;
                rotated = true;
            }
        }
        Ok(rotated)
    }

    fn finite(&self) -> Result<(), Error> {
        if self.support.values.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Error::NonFinite)
        }
    }
}

impl Program<'_> {
    fn word(&self, index: usize) -> &[u64] {
        &self.words[index * self.stride..(index + 1) * self.stride]
    }

    fn row(&self, row: usize, scratch: &mut Scratch, capacity: usize) -> Result<Estimate, Error> {
        let start = self.observables[row];
        let stop = self.observables[row + 1];
        scratch.load(self, start..stop, capacity)?;
        let mut result = Estimate {
            peak: scratch.support.values.len(),
            ..Estimate::default()
        };
        scratch.finite()?;
        result.record(
            scratch
                .support
                .prune(self.tau, self.max_weight, self.max_terms)?,
        );
        scratch.collect_live();
        let damp = 1.0 - self.noise;
        let damping = [1.0, damp, damp * damp];
        for interval in self.steps.windows(2) {
            if scratch.support.values.is_empty() {
                break;
            }
            let (a, b) = (interval[0], interval[1]);
            if a == b {
                continue;
            }
            let wires = self.gates[a].wires();
            if !scratch.active(wires) {
                continue;
            }
            if self.noise > 0.0 {
                for (index, value) in scratch.support.values.iter_mut().enumerate() {
                    let word = scratch.support.words.word(index);
                    let hit = wires.iter().filter(|&&wire| digit(word, wire) != 0).count();
                    *value *= damping[hit];
                }
            }
            let rotated = scratch.apply(&self.gates[a..b], &self.factors[a..b], capacity)?;
            result.peak = result.peak.max(scratch.support.values.len());
            if self.noise > 0.0 || rotated || (wires.len() == 2 && self.max_weight != usize::MAX) {
                scratch.finite()?;
                result.record(
                    scratch
                        .support
                        .prune(self.tau, self.max_weight, self.max_terms)?,
                );
            }
        }
        result.terms = scratch.support.values.len();
        result.expectation = if self.overlap {
            scratch
                .support
                .words
                .ensure_index()
                .ok_or(Error::Capacity)?;
            let seed = self.word(start);
            scratch
                .support
                .words
                .find(seed, fingerprint(seed))
                .map_or(0.0, |i| scratch.support.values[i])
        } else {
            scratch.support.seed_adjoint()
        };
        if [result.expectation, result.hs, result.op, result.deficit]
            .iter()
            .any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(result)
    }

    fn run(&self, results: &mut [Estimate], slots: usize, per_row: usize) -> Result<(), Error> {
        let available = thread::available_parallelism().map_or(1, usize::from);
        let batch = results.len();
        // A small batch of short suffixes is cheaper to evaluate on the caller.
        let jobs_per_worker = 512_usize.div_ceil(self.gates.len().max(1)).max(4);
        let workers = (slots / per_row)
            .max(1)
            .min(batch.div_ceil(jobs_per_worker))
            .min(available);
        let capacity = slots.min(per_row);
        if workers <= 1 || batch < 4 {
            let mut scratch = Scratch::new(self.stride, capacity)?;
            for (index, output) in results.iter_mut().enumerate() {
                *output = self.row(index, &mut scratch, capacity)?;
            }
            return Ok(());
        }
        let chunk = batch.div_ceil(workers);
        thread::scope(|scope| {
            let mut handles = reserved(workers).ok_or(Error::Capacity)?;
            for (part, output) in results.chunks_mut(chunk).enumerate() {
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || -> Result<(), Error> {
                            let mut scratch = Scratch::new(self.stride, capacity)?;
                            for (offset, row) in output.iter_mut().enumerate() {
                                *row = self.row(part * chunk + offset, &mut scratch, capacity)?;
                            }
                            Ok(())
                        })
                        .map_err(|_| Error::Workers)?,
                );
            }
            for handle in handles {
                handle.join().map_err(|_| Error::Workers)??;
            }
            Ok(())
        })
    }
}

fn offsets_valid(offsets: &[usize], count: usize) -> bool {
    offsets[0] == 0
        && offsets.last() == Some(&count)
        && offsets.windows(2).all(|pair| pair[0] <= pair[1])
}

unsafe fn prepare(input: &Input) -> Result<Program<'_>, Error> {
    if input.blocks == 0
        || input.max_terms == 0
        || input.capacity == 0
        || input.observable_count == 0
        || input.scratch_slots == 0
        || !input.tau.is_finite()
        || input.tau < 0.0
        || !(0.0..=1.0).contains(&input.noise)
        || input.overlap > 1
    {
        return Err(Error::Input);
    }
    let stride = input.blocks.checked_mul(2).ok_or(Error::Input)?;
    let words_len = input.term_count.checked_mul(stride).ok_or(Error::Input)?;
    let rows_len = input.observable_count.checked_add(1).ok_or(Error::Input)?;
    let steps_len = input.step_count.checked_add(1).ok_or(Error::Input)?;
    let (words, coefficients, observables, gates, angles, steps) = unsafe {
        (
            buffer(input.words, words_len).ok_or(Error::Input)?,
            buffer(input.coefficients, input.term_count).ok_or(Error::Input)?,
            buffer(input.observables, rows_len).ok_or(Error::Input)?,
            buffer(input.gates, input.gate_count).ok_or(Error::Input)?,
            buffer(input.angles, input.gate_count).ok_or(Error::Input)?,
            buffer(input.steps, steps_len).ok_or(Error::Input)?,
        )
    };
    if !offsets_valid(observables, input.term_count)
        || !offsets_valid(steps, input.gate_count)
        || gates
            .iter()
            .any(|gate| gate.inverse(input.blocks).is_none())
        || steps.windows(2).any(|p| {
            let group = &gates[p[0]..p[1]];
            group
                .first()
                .is_some_and(|first| group.iter().any(|gate| gate.wires() != first.wires()))
        })
        || coefficients.iter().chain(angles).any(|v| !v.is_finite())
        || (input.overlap == 1 && observables.windows(2).any(|p| p[1] - p[0] != 1))
    {
        return Err(Error::Input);
    }
    let mut factors = reserved(gates.len()).ok_or(Error::Capacity)?;
    factors.extend(gates.iter().zip(angles).map(|(gate, angle)| {
        if gate.axis == 0 {
            (0.0, 1.0)
        } else {
            angle.sin_cos()
        }
    }));
    Ok(Program {
        words,
        coefficients,
        observables,
        gates,
        factors,
        steps,
        stride,
        max_terms: input.max_terms,
        max_weight: input.max_weight,
        tau: input.tau,
        noise: input.noise,
        overlap: input.overlap == 1,
    })
}

unsafe fn run(input: &Input, outputs: *mut Estimate) -> Result<(), Error> {
    let program = unsafe { prepare(input)? };
    let outputs = unsafe { buffer_mut(outputs, input.observable_count) }.ok_or(Error::Input)?;
    program.run(outputs, input.scratch_slots, input.capacity)
}

#[no_mangle]
pub unsafe extern "C" fn openqml_propagate_pauli(
    input: *const Input,
    outputs: *mut Estimate,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() {
            return Error::Input as i32;
        }
        match unsafe { run(&*input, outputs) } {
            Ok(()) => 0,
            Err(error) => error as i32,
        }
    })
}

fn shaded(
    program: &Program,
    capacity: usize,
    channels: &[usize],
    masks: &[u64],
    mut work: usize,
    observable_bound: f64,
    bounds: &mut [f64],
) -> Result<(), Error> {
    let mut scratch = Scratch::new(program.stride, capacity)?;
    scratch.load(program, 0..program.coefficients.len(), capacity)?;
    scratch.finite()?;
    scratch.collect_live();
    let mut discarded = scratch
        .support
        .prune(0.0, usize::MAX, program.max_terms)?
        .l1;
    let mut cursor = channels.len();
    let mut detailed = true;
    for (step, interval) in program.steps.windows(2).enumerate() {
        let original_index = program.steps.len() - 2 - step;
        while cursor > 0 && channels[cursor - 1] == original_index {
            cursor -= 1;
            let word = &masks[cursor * program.stride..(cursor + 1) * program.stride];
            let active = word
                .chunks_exact(2)
                .zip(scratch.live.chunks_exact(2))
                .any(|(p, l)| (p[0] | p[1]) & (l[0] | l[1]) != 0);
            bounds[cursor] = if !active {
                0.0
            } else if detailed && work >= scratch.support.values.len() {
                work -= scratch.support.values.len();
                let sensitivity = scratch
                    .support
                    .values
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| anticommutes(scratch.support.words.word(*i), word))
                    .map(|(_, value)| value.abs())
                    .sum::<f64>();
                // Round the sum outward before clipping to the original observable norm bound.
                let slack = (scratch.support.values.len() as f64 + 4.0) * f64::EPSILON;
                observable_bound.min((sensitivity + discarded) * (1.0 + slack))
            } else {
                observable_bound
            };
        }
        if cursor == 0 {
            break;
        }
        let (a, b) = (interval[0], interval[1]);
        if a == b || !scratch.active(program.gates[a].wires()) || !detailed {
            continue;
        }
        for i in a..b {
            let size = scratch.support.values.len();
            if work < size {
                detailed = false;
                break;
            }
            work -= size;
            let gate = &program.gates[i];
            if gate.axis == 0 {
                scratch.support.clifford(gate, &gate.table);
            } else {
                let (sine, cosine) = program.factors[i];
                if sine == 0.0 && cosine == 1.0 {
                    continue;
                }
                scratch.support.forward(gate, sine, cosine, capacity)?;
                scratch.finite()?;
                let loss = scratch
                    .support
                    .prune(0.0, usize::MAX, program.max_terms)?
                    .l1;
                discarded += loss;
                if loss > 0.0 {
                    discarded *= 1.0 + (size as f64 + 4.0) * f64::EPSILON;
                }
            }
        }
    }
    Ok(())
}

unsafe fn run_shaded(
    input: &Input,
    channels: *const usize,
    masks: *const u64,
    count: usize,
    work: usize,
    observable_bound: f64,
    bounds: *mut f64,
) -> Result<(), Error> {
    if input.observable_count != 1 || !observable_bound.is_finite() || observable_bound < 0.0 {
        return Err(Error::Input);
    }
    let program = unsafe { prepare(input)? };
    let words = count.checked_mul(program.stride).ok_or(Error::Input)?;
    let (channels, masks, bounds) = unsafe {
        (
            buffer(channels, count).ok_or(Error::Input)?,
            buffer(masks, words).ok_or(Error::Input)?,
            buffer_mut(bounds, count).ok_or(Error::Input)?,
        )
    };
    if channels.last().is_some_and(|&i| i >= input.step_count)
        || channels.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(Error::Input);
    }
    shaded(
        &program,
        input.capacity.min(input.scratch_slots),
        channels,
        masks,
        work,
        observable_bound,
        bounds,
    )
}

#[no_mangle]
pub unsafe extern "C" fn openqml_shaded_lightcone(
    input: *const Input,
    channels: *const usize,
    masks: *const u64,
    count: usize,
    work: usize,
    observable_bound: f64,
    bounds: *mut f64,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() {
            return Error::Input as i32;
        }
        match unsafe {
            run_shaded(
                &*input,
                channels,
                masks,
                count,
                work,
                observable_bound,
                bounds,
            )
        } {
            Ok(()) => 0,
            Err(error) => error as i32,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_step_groups_with_incompatible_wires() {
        let words = [0, 1_u64];
        let coefficients = [1.0];
        let observables = [0, 1_usize];
        let gates = [
            Gate {
                wires: [0, 0],
                table: [0; 16],
                arity: 1,
                axis: 1,
            },
            Gate {
                wires: [1, 0],
                table: [0; 16],
                arity: 1,
                axis: 1,
            },
        ];
        let angles = [0.3, 0.4];
        let grouped = [0, 2_usize];
        let input = Input {
            words: words.as_ptr(),
            coefficients: coefficients.as_ptr(),
            observables: observables.as_ptr(),
            gates: gates.as_ptr(),
            angles: angles.as_ptr(),
            steps: grouped.as_ptr(),
            term_count: 1,
            observable_count: 1,
            gate_count: 2,
            step_count: 1,
            blocks: 1,
            max_terms: 8,
            max_weight: 2,
            capacity: 16,
            scratch_slots: 16,
            tau: 0.0,
            noise: 1.0,
            overlap: 0,
        };
        assert!(unsafe { prepare(&input) }.is_err());
        let separate = [0, 1, 2_usize];
        let valid = Input {
            steps: separate.as_ptr(),
            step_count: 2,
            ..input
        };
        assert!(unsafe { prepare(&valid) }.is_ok());
    }
}
