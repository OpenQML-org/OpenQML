//! Sparse reversible Pauli sweeps and angle cotangents.

use std::thread;

use crate::ffi::{buffer, buffer_mut};
use crate::pauli_words::{diagonal, digit, fingerprint, xor_digits, WordArena};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gate {
    wires: [usize; 2],
    table: [i8; 16],
    arity: u8,
    axis: u8,
}

#[repr(C)]
pub struct Input {
    words: *const u64,
    offsets: *const usize,
    term_ids: *const usize,
    coefficients: *const f64,
    gates: *const Gate,
    angles: *const f64,
    cotangents: *const f64,
    word_count: usize,
    term_count: usize,
    observables: usize,
    rows: usize,
    blocks: usize,
    gate_count: usize,
    capacity: usize,
    total_slots: usize,
    scratch_slots: usize,
    workers: usize,
    work: u64,
    reverse: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(i32)]
enum Error {
    Input = 1,
    Support = 2,
    NonFinite = 3,
    Work = 4,
    Worker = 5,
}

impl Gate {
    fn inverse(&self, blocks: usize) -> Result<[i8; 16], Error> {
        if !(1..=2).contains(&self.arity) || self.axis > 3 {
            return Err(Error::Input);
        }
        let wires = self.wires();
        if wires.iter().any(|&q| q / 64 >= blocks) || (wires.len() == 2 && wires[0] == wires[1]) {
            return Err(Error::Input);
        }
        let mut inverse = [0; 16];
        if self.axis == 0 {
            let len = 1 << (2 * self.arity);
            for (source, &encoded) in self.table[..len].iter().enumerate() {
                let target = usize::from(encoded.unsigned_abs());
                if target == 0 || target > len || inverse[target - 1] != 0 {
                    return Err(Error::Input);
                }
                inverse[target - 1] = encoded.signum() * (source as i8 + 1);
            }
        }
        Ok(inverse)
    }

    fn wires(&self) -> &[usize] {
        &self.wires[..usize::from(self.arity)]
    }

    fn clifford(&self, word: &mut [u64], table: &[i8; 16]) -> f64 {
        let wires = self.wires();
        let mut encoded = 0;
        for &wire in wires {
            encoded = (encoded << 2) | digit(word, wire);
        }
        let target = table[encoded];
        let different = encoded ^ usize::from(target.unsigned_abs() - 1);
        if different != 0 {
            let shifts = [different >> 2, different & 3];
            xor_digits(word, wires, &shifts[2 - wires.len()..]);
        }
        f64::from(target.signum())
    }

    fn partner(&self, word: &[u64], partner: &mut [u64]) -> Option<f64> {
        let axis = usize::from(self.axis);
        let wires = self.wires();
        let mut exponent = 1;
        let mut odd = false;
        for &wire in wires {
            let digit = digit(word, wire);
            odd ^= digit != 0 && digit != axis;
            // The phase of iGP depends only on the sites where G acts.
            exponent += i32::from(axis == 3) + i32::from(digit == 3)
                - i32::from((axis ^ digit) == 3)
                + 2 * ((axis >> 1) & (digit & 1)) as i32;
        }
        if !odd {
            return None;
        }
        partner.copy_from_slice(word);
        xor_digits(partner, wires, &[axis, axis]);
        let sign = if exponent.rem_euclid(4) == 0 {
            1.0
        } else {
            -1.0
        };
        Some(sign)
    }
}

struct Support {
    words: WordArena,
    values: Vec<f64>,
    adjoints: Vec<f64>,
    partner: Vec<u64>,
}

impl Support {
    fn new(stride: usize, capacity: usize) -> Self {
        Self {
            words: WordArena::new(stride, capacity),
            values: Vec::with_capacity(capacity),
            adjoints: Vec::with_capacity(capacity),
            partner: vec![0; stride],
        }
    }

    fn clifford(&mut self, gate: &Gate, table: &[i8; 16]) {
        // Clifford conjugation is a permutation. Rotations need the index,
        // but a run of Clifford gates can leave it stale until the next rotation.
        let values = &mut self.values;
        let adjoints = &mut self.adjoints;
        self.words.for_each_mut(|index, word| {
            let sign = gate.clifford(word, table);
            values[index] *= sign;
            adjoints[index] *= sign;
        });
    }

    fn forward(
        &mut self,
        gate: &Gate,
        sine: f64,
        cosine: f64,
        capacity: usize,
    ) -> Result<(), Error> {
        self.words.ensure_index();
        for index in 0..self.values.len() {
            let Some(sign) = gate.partner(self.words.word(index), &mut self.partner) else {
                continue;
            };
            let hash = fingerprint(&self.partner);
            let other = self.words.find(&self.partner, hash);
            if other.is_some_and(|j| j < index) {
                continue;
            }
            let a = self.values[index];
            let b = other.map_or(0.0, |j| self.values[j]);
            let signed = sign * sine;
            self.values[index] = cosine * a - signed * b;
            let updated = signed * a + cosine * b;
            if let Some(j) = other {
                self.values[j] = updated;
            } else {
                if self.values.len() == capacity {
                    return Err(Error::Support);
                }
                self.words.push(&self.partner, hash);
                self.values.push(updated);
                self.adjoints.push(0.0);
            }
        }
        Ok(())
    }

    fn backward(
        &mut self,
        gate: &Gate,
        sine: f64,
        cosine: f64,
        original: usize,
    ) -> Result<f64, Error> {
        self.words.ensure_index();
        let mut derivative = 0.0;
        for index in 0..self.values.len() {
            let Some(sign) = gate.partner(self.words.word(index), &mut self.partner) else {
                continue;
            };
            let other = self
                .words
                .find(&self.partner, fingerprint(&self.partner))
                .ok_or(Error::Input)?;
            if other < index {
                continue;
            }
            let (a, b) = (self.values[index], self.values[other]);
            let (u, v) = (self.adjoints[index], self.adjoints[other]);
            derivative += sign * (v * a - u * b);
            let signed = sign * sine;
            (self.values[index], self.values[other]) =
                (cosine * a + signed * b, cosine * b - signed * a);
            (self.adjoints[index], self.adjoints[other]) =
                (cosine * u + signed * v, cosine * v - signed * u);
        }
        self.words.truncate(original);
        self.values.truncate(original);
        self.adjoints.truncate(original);
        if !derivative.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(derivative)
    }

    fn compact_nonzero(&mut self) {
        let mut count = 0;
        for index in 0..self.values.len() {
            let value = self.values[index];
            if value != 0.0 {
                if count != index {
                    self.words.retain_prefix_word(index, count);
                    self.values[count] = value;
                }
                count += 1;
            }
        }
        self.words.truncate(count);
        self.values.truncate(count);
        self.adjoints.truncate(count);
    }

    fn seed_adjoint(&mut self) -> f64 {
        // Neumaier summation for diagonal terms with cancellation.
        let (mut sum, mut residue) = (0.0_f64, 0.0);
        for (index, (&value, adjoint)) in self.values.iter().zip(&mut self.adjoints).enumerate() {
            if diagonal(self.words.word(index)) {
                *adjoint = 1.0;
                let next = sum + value;
                residue += if sum.abs() >= value.abs() {
                    (sum - next) + value
                } else {
                    (value - next) + sum
                };
                sum = next;
            }
        }
        sum + residue
    }
}

struct Program<'a> {
    words: &'a [u64],
    stride: usize,
    offsets: &'a [usize],
    ids: &'a [usize],
    coefficients: &'a [f64],
    gates: &'a [Gate],
    inverse: Vec<[i8; 16]>,
}

struct Scratch {
    support: Support,
    factors: Vec<(f64, f64)>,
    checkpoints: Vec<usize>,
}

impl Scratch {
    fn new(program: &Program, capacity: usize, reverse: bool) -> Self {
        let initial = (program.words.len() / program.stride)
            .saturating_mul(2)
            .min(capacity)
            .min(1024);
        Self {
            support: Support::new(program.stride, initial),
            factors: Vec::with_capacity(program.gates.len()),
            checkpoints: Vec::with_capacity(if reverse { program.gates.len() } else { 0 }),
        }
    }

    fn reset(&mut self) {
        self.support.words.clear();
        self.support.values.clear();
        self.support.adjoints.clear();
    }

    fn add_observable(
        &mut self,
        program: &Program,
        observable: usize,
        weight: f64,
        capacity: usize,
    ) -> Result<(), Error> {
        let terms = program.offsets[observable]..program.offsets[observable + 1];
        for term in terms {
            let id = program.ids[term];
            let word = &program.words[id * program.stride..(id + 1) * program.stride];
            let hash = fingerprint(word);
            let value = weight * program.coefficients[term];
            if let Some(index) = self.support.words.find(word, hash) {
                self.support.values[index] += value;
            } else {
                if self.support.values.len() == capacity {
                    return Err(Error::Support);
                }
                self.support.words.push(word, hash);
                self.support.values.push(value);
                self.support.adjoints.push(0.0);
            }
        }
        Ok(())
    }

    fn sweep(
        &mut self,
        program: &Program,
        capacity: usize,
        work: &mut u64,
        mut gradient: Option<&mut [f64]>,
    ) -> Result<f64, Error> {
        self.checkpoints.clear();
        for (gate, &(sine, cosine)) in program.gates.iter().zip(&self.factors) {
            *work = work
                .checked_sub(self.support.values.len() as u64)
                .ok_or(Error::Work)?;
            if gradient.is_some() {
                self.checkpoints.push(self.support.values.len());
            }
            if gate.axis == 0 {
                self.support.clifford(gate, &gate.table);
            } else {
                self.support.forward(gate, sine, cosine, capacity)?;
            }
        }
        let value = self.support.seed_adjoint();
        if !value.is_finite() || self.support.values.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        if let Some(gradient) = gradient.as_mut() {
            for index in (0..program.gates.len()).rev() {
                *work = work
                    .checked_sub(self.support.values.len() as u64)
                    .ok_or(Error::Work)?;
                let gate = &program.gates[index];
                if gate.axis == 0 {
                    self.support.clifford(gate, &program.inverse[index]);
                    gradient[index] = 0.0;
                } else {
                    let (sine, cosine) = self.factors[index];
                    gradient[index] =
                        self.support
                            .backward(gate, sine, cosine, self.checkpoints[index])?;
                }
            }
        }
        Ok(value)
    }

    fn row(
        &mut self,
        program: &Program,
        angles: &[f64],
        cotangent: Option<&[f64]>,
        capacity: usize,
        mut work: u64,
        output: &mut [f64],
    ) -> Result<(), Error> {
        self.factors.clear();
        self.factors
            .extend(program.gates.iter().zip(angles).map(|(gate, &angle)| {
                if gate.axis == 0 {
                    (0.0, 1.0)
                } else {
                    angle.sin_cos()
                }
            }));
        if let Some(cotangent) = cotangent {
            self.reset();
            for (index, &weight) in cotangent.iter().enumerate() {
                if weight != 0.0 {
                    self.add_observable(program, index, weight, capacity)?;
                }
            }
            if self.support.values.iter().any(|value| !value.is_finite()) {
                return Err(Error::NonFinite);
            }
            if self.support.values.contains(&0.0) {
                self.support.compact_nonzero();
            }
            if self.support.values.is_empty() {
                output.fill(0.0);
            } else {
                let (value, gradient) = output.split_at_mut(1);
                value[0] = self.sweep(program, capacity, &mut work, Some(gradient))?;
            }
        } else {
            for (index, value) in output.iter_mut().enumerate() {
                self.reset();
                self.add_observable(program, index, 1.0, capacity)?;
                *value = self.sweep(program, capacity, &mut work, None)?;
            }
        }
        Ok(())
    }
}

struct Batch<'a> {
    program: Program<'a>,
    angles: &'a [f64],
    cotangents: Option<&'a [f64]>,
    observables: usize,
    work: u64,
}

impl Batch<'_> {
    fn row(
        &self,
        index: usize,
        scratch: &mut Scratch,
        capacity: usize,
        output: &mut [f64],
    ) -> Result<(), Error> {
        let gates = self.program.gates.len();
        let cotangent = self
            .cotangents
            .map(|rows| &rows[index * self.observables..(index + 1) * self.observables]);
        scratch.row(
            &self.program,
            &self.angles[index * gates..(index + 1) * gates],
            cotangent,
            capacity,
            self.work,
            output,
        )
    }

    fn execute(
        &self,
        output: &mut [f64],
        stride: usize,
        slots: usize,
        scratch_slots: usize,
        max_terms: usize,
        requested: usize,
    ) -> Result<(), Error> {
        let rows = output.len() / stride;
        let available = thread::available_parallelism().map_or(1, usize::from);
        let requested = if requested == 0 {
            available
        } else {
            requested.min(available)
        };
        let minimum = scratch_slots.checked_add(1).ok_or(Error::Input)?;
        if slots < minimum {
            return Err(Error::Support);
        }
        let workers = rows.min(slots / minimum).min(requested);
        let capacity = max_terms.min(slots - scratch_slots);
        if workers <= 1 {
            let mut scratch = Scratch::new(&self.program, capacity, self.cotangents.is_some());
            for (index, row) in output.chunks_exact_mut(stride).enumerate() {
                self.row(index, &mut scratch, capacity, row)?;
            }
            return Ok(());
        }

        // Split temporary support across workers. A row that needs more space
        // can be retried at the full limit after the other workspaces are freed.
        let parallel_capacity = max_terms.min(slots / workers - scratch_slots);
        let mut status = vec![Ok(()); rows];
        let per_worker = rows.div_ceil(workers);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (worker, (chunk, results)) in output
                .chunks_mut(per_worker * stride)
                .zip(status.chunks_mut(per_worker))
                .enumerate()
            {
                let handle = thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let mut scratch = Scratch::new(
                            &self.program,
                            parallel_capacity,
                            self.cotangents.is_some(),
                        );
                        for (offset, (row, status)) in
                            chunk.chunks_exact_mut(stride).zip(results).enumerate()
                        {
                            *status = self.row(
                                worker * per_worker + offset,
                                &mut scratch,
                                parallel_capacity,
                                row,
                            );
                        }
                    })
                    .map_err(|_| Error::Worker)?;
                handles.push(handle);
            }
            for handle in handles {
                handle.join().map_err(|_| Error::Worker)?;
            }
            Ok(())
        })?;
        let mut scratch = Scratch::new(&self.program, capacity, self.cotangents.is_some());
        for (index, (row, outcome)) in output.chunks_exact_mut(stride).zip(status).enumerate() {
            if outcome == Err(Error::Support) && parallel_capacity < capacity {
                self.row(index, &mut scratch, capacity, row)?;
            } else {
                outcome?;
            }
        }
        Ok(())
    }
}

unsafe fn run(input: &Input, output: *mut f64) -> Result<(), Error> {
    if input.observables == 0
        || input.capacity == 0
        || input.total_slots == 0
        || input.blocks == 0
        || input.reverse > 1
    {
        return Err(Error::Input);
    }
    let word_stride = input.blocks.checked_mul(2).ok_or(Error::Input)?;
    let words_len = word_stride
        .checked_mul(input.word_count)
        .ok_or(Error::Input)?;
    let offsets_len = input.observables.checked_add(1).ok_or(Error::Input)?;
    let angles_len = input
        .gate_count
        .checked_mul(input.rows)
        .ok_or(Error::Input)?;
    let reverse = input.reverse == 1;
    let stride = if reverse {
        input.gate_count.checked_add(1).ok_or(Error::Input)?
    } else {
        input.observables
    };
    let output_len = stride.checked_mul(input.rows).ok_or(Error::Input)?;
    let cotangents_len = if reverse {
        input
            .observables
            .checked_mul(input.rows)
            .ok_or(Error::Input)?
    } else {
        0
    };
    let (words, offsets, ids, coefficients, gates, angles, cotangents, output) = unsafe {
        (
            buffer(input.words, words_len).ok_or(Error::Input)?,
            buffer(input.offsets, offsets_len).ok_or(Error::Input)?,
            buffer(input.term_ids, input.term_count).ok_or(Error::Input)?,
            buffer(input.coefficients, input.term_count).ok_or(Error::Input)?,
            buffer(input.gates, input.gate_count).ok_or(Error::Input)?,
            buffer(input.angles, angles_len).ok_or(Error::Input)?,
            buffer(input.cotangents, cotangents_len).ok_or(Error::Input)?,
            buffer_mut(output, output_len).ok_or(Error::Input)?,
        )
    };
    if offsets[0] != 0
        || offsets[input.observables] != ids.len()
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
        || ids.iter().any(|&id| id >= input.word_count)
        || coefficients
            .iter()
            .chain(angles)
            .chain(cotangents)
            .any(|x| !x.is_finite())
    {
        return Err(Error::Input);
    }
    let program = Program {
        words,
        stride: word_stride,
        offsets,
        ids,
        coefficients,
        gates,
        inverse: gates
            .iter()
            .map(|gate| gate.inverse(input.blocks))
            .collect::<Result<_, _>>()?,
    };
    Batch {
        program,
        angles,
        cotangents: reverse.then_some(cotangents),
        observables: input.observables,
        work: input.work,
    }
    .execute(
        output,
        stride,
        input.total_slots,
        input.scratch_slots,
        input.capacity,
        input.workers,
    )
}

/// Run a batch of forward or paired sweeps on a shared sparse Pauli program.
/// # Safety
/// All pointers must refer to initialized arrays with the declared lengths.
/// The output array must be exclusively owned for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn openqml_pauli_rewind(input: *const Input, output: *mut f64) -> i32 {
    if input.is_null() || !input.is_aligned() {
        return Error::Input as i32;
    }
    match unsafe { run(&*input, output) } {
        Ok(()) => 0,
        Err(error) => error as i32,
    }
}
