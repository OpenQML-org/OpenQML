//! Sparse reversible Pauli sweeps and angle cotangents.

use std::{collections::HashMap, ptr, sync::Arc};

use crate::ffi::buffer;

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
    weights: *const f64,
    gates: *const Gate,
    angles: *const f64,
    word_count: usize,
    blocks: usize,
    gate_count: usize,
    capacity: usize,
    work: u64,
    reverse: u8,
}

#[repr(C)]
pub struct Output {
    value: f64,
    work: u64,
}

#[derive(Debug)]
#[repr(i32)]
enum Error {
    Input = 1,
    Support = 2,
    NonFinite = 3,
    Work = 4,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Word {
    Inline([u64; 2]),
    Wide(Arc<[u64]>),
}

impl Word {
    fn from(blocks: &[u64]) -> Self {
        match blocks {
            [x, z] => Self::Inline([*x, *z]),
            _ => Self::Wide(Arc::from(blocks)),
        }
    }

    fn blocks(&self) -> &[u64] {
        match self {
            Self::Inline(blocks) => blocks,
            Self::Wide(blocks) => blocks,
        }
    }

    fn blocks_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(blocks) => blocks,
            Self::Wide(blocks) => Arc::make_mut(blocks),
        }
    }

    fn digit(&self, wire: usize) -> usize {
        let offset = (wire / 64) * 2;
        let shift = wire % 64;
        let blocks = self.blocks();
        (((blocks[offset] >> shift) & 1) | (((blocks[offset + 1] >> shift) & 1) << 1)) as usize
    }

    fn xor(&mut self, wires: &[usize], digits: &[usize]) {
        let blocks = self.blocks_mut();
        for (&wire, &digit) in wires.iter().zip(digits) {
            let offset = (wire / 64) * 2;
            let shift = wire % 64;
            blocks[offset] ^= ((digit & 1) as u64) << shift;
            blocks[offset + 1] ^= ((digit >> 1) as u64) << shift;
        }
    }

    fn diagonal(&self) -> bool {
        self.blocks().iter().step_by(2).all(|&x| x == 0)
    }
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

    fn clifford(&self, word: &mut Word, table: &[i8; 16]) -> f64 {
        let wires = self.wires();
        let mut encoded = 0;
        for &wire in wires {
            encoded = (encoded << 2) | word.digit(wire);
        }
        let target = table[encoded];
        let different = encoded ^ usize::from(target.unsigned_abs() - 1);
        if different != 0 {
            let shifts = [different >> 2, different & 3];
            word.xor(wires, &shifts[2 - wires.len()..]);
        }
        f64::from(target.signum())
    }

    fn partner(&self, word: &Word) -> Option<(Word, f64)> {
        let axis = usize::from(self.axis);
        let wires = self.wires();
        let mut exponent = 1;
        let mut odd = false;
        for &wire in wires {
            let digit = word.digit(wire);
            odd ^= digit != 0 && digit != axis;
            // The phase of iGP depends only on the sites where G acts.
            exponent += i32::from(axis == 3) + i32::from(digit == 3)
                - i32::from((axis ^ digit) == 3)
                + 2 * ((axis >> 1) & (digit & 1)) as i32;
        }
        if !odd {
            return None;
        }
        let mut partner = word.clone();
        partner.xor(wires, &[axis, axis]);
        let sign = if exponent.rem_euclid(4) == 0 {
            1.0
        } else {
            -1.0
        };
        Some((partner, sign))
    }
}

struct Entry {
    word: Word,
    value: f64,
    adjoint: f64,
}

#[derive(Default)]
struct Support {
    entries: Vec<Entry>,
    positions: HashMap<Word, usize>,
}

impl Support {
    fn push(&mut self, word: Word, value: f64) {
        self.positions.insert(word.clone(), self.entries.len());
        self.entries.push(Entry {
            word,
            value,
            adjoint: 0.0,
        });
    }

    fn clifford(&mut self, gate: &Gate, table: &[i8; 16]) {
        self.positions.clear();
        for (index, entry) in self.entries.iter_mut().enumerate() {
            let sign = gate.clifford(&mut entry.word, table);
            entry.value *= sign;
            entry.adjoint *= sign;
            self.positions.insert(entry.word.clone(), index);
        }
    }

    fn forward(
        &mut self,
        gate: &Gate,
        sine: f64,
        cosine: f64,
        capacity: usize,
    ) -> Result<(), Error> {
        for index in 0..self.entries.len() {
            let entry = &self.entries[index];
            let Some((partner, sign)) = gate.partner(&entry.word) else {
                continue;
            };
            let other = self.positions.get(&partner).copied();
            if other.is_some_and(|j| j < index) {
                continue;
            }
            let a = entry.value;
            let b = other.map_or(0.0, |j| self.entries[j].value);
            let signed = sign * sine;
            self.entries[index].value = cosine * a - signed * b;
            let updated = signed * a + cosine * b;
            if let Some(j) = other {
                self.entries[j].value = updated;
            } else {
                if self.entries.len() == capacity {
                    return Err(Error::Support);
                }
                self.push(partner, updated);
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
        let mut derivative = 0.0;
        for index in 0..self.entries.len() {
            let a = &self.entries[index];
            let Some((partner, sign)) = gate.partner(&a.word) else {
                continue;
            };
            let other = *self.positions.get(&partner).ok_or(Error::Input)?;
            if other < index {
                continue;
            }
            let b = &self.entries[other];
            derivative += sign * (b.adjoint * a.value - a.adjoint * b.value);
            let signed = sign * sine;
            let left = (
                cosine * a.value + signed * b.value,
                cosine * a.adjoint + signed * b.adjoint,
            );
            let right = (
                cosine * b.value - signed * a.value,
                cosine * b.adjoint - signed * a.adjoint,
            );
            (self.entries[index].value, self.entries[index].adjoint) = left;
            (self.entries[other].value, self.entries[other].adjoint) = right;
        }
        for entry in self.entries.drain(original..) {
            self.positions.remove(&entry.word);
        }
        if !derivative.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(derivative)
    }

    fn seed_adjoint(&mut self) -> f64 {
        // Neumaier summation for diagonal terms with cancellation.
        let (mut sum, mut residue) = (0.0_f64, 0.0);
        for entry in &mut self.entries {
            if entry.word.diagonal() {
                entry.adjoint = 1.0;
                let next = sum + entry.value;
                residue += if sum.abs() >= entry.value.abs() {
                    (sum - next) + entry.value
                } else {
                    (entry.value - next) + sum
                };
                sum = next;
            }
        }
        sum + residue
    }
}

fn run(
    input: &Input,
    words: &[u64],
    weights: &[f64],
    gates: &[Gate],
    angles: &[f64],
) -> Result<(Output, Vec<f64>), Error> {
    if input.capacity == 0 || input.blocks == 0 || input.reverse > 1 {
        return Err(Error::Input);
    }
    if weights.len() > input.capacity {
        return Err(Error::Support);
    }
    let reverse = input.reverse == 1;
    let mut support = Support::default();
    for (word, &weight) in words.chunks_exact(2 * input.blocks).zip(weights) {
        let word = Word::from(word);
        if support.positions.contains_key(&word) || !weight.is_finite() {
            return Err(Error::Input);
        }
        support.push(word, weight);
    }
    let mut work = input.work;
    let mut tape = Vec::new();
    for (gate, &angle) in gates.iter().zip(angles) {
        work = work
            .checked_sub(support.entries.len() as u64)
            .ok_or(Error::Work)?;
        let inverse = gate.inverse(input.blocks)?;
        if gate.axis == 0 {
            support.clifford(gate, &gate.table);
            if reverse {
                tape.push((inverse, 0, 0.0, 0.0));
            }
        } else {
            if !angle.is_finite() {
                return Err(Error::Input);
            }
            let (sine, cosine) = angle.sin_cos();
            if reverse {
                tape.push((inverse, support.entries.len(), sine, cosine));
            }
            support.forward(gate, sine, cosine, input.capacity)?;
        }
    }
    let value = support.seed_adjoint();
    if !value.is_finite() || support.entries.iter().any(|entry| !entry.value.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut derivatives = Vec::new();
    if reverse {
        for (gate, (inverse, original, sine, cosine)) in gates.iter().zip(tape).rev() {
            work = work
                .checked_sub(support.entries.len() as u64)
                .ok_or(Error::Work)?;
            if gate.axis == 0 {
                support.clifford(gate, &inverse);
                derivatives.push(0.0);
            } else {
                derivatives.push(support.backward(gate, sine, cosine, original)?);
            }
        }
        derivatives.reverse();
    }
    Ok((Output { value, work }, derivatives))
}

/// Run a forward or paired reversible sweep over contiguous, caller-owned arrays.
///
/// # Safety
/// Pointers must reference the declared structures and arrays, and outputs must
/// have exclusive access for the call. A reverse sweep needs one derivative per gate.
#[no_mangle]
pub unsafe extern "C" fn openqml_pauli_rewind(
    input: *const Input,
    output: *mut Output,
    gradient: *mut f64,
) -> i32 {
    if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
        return Error::Input as i32;
    }
    let input = unsafe { &*input };
    if input.reverse == 1 && input.gate_count > 0 && (gradient.is_null() || !gradient.is_aligned())
    {
        return Error::Input as i32;
    }
    let result = (|| {
        let word_len = input
            .blocks
            .checked_mul(2)
            .and_then(|length| length.checked_mul(input.word_count))
            .ok_or(Error::Input)?;
        let (words, weights, gates, angles) = unsafe {
            (
                buffer(input.words, word_len).ok_or(Error::Input)?,
                buffer(input.weights, input.word_count).ok_or(Error::Input)?,
                buffer(input.gates, input.gate_count).ok_or(Error::Input)?,
                buffer(input.angles, input.gate_count).ok_or(Error::Input)?,
            )
        };
        run(input, words, weights, gates, angles)
    })();
    match result {
        Ok((info, derivatives)) => {
            if !derivatives.is_empty() {
                unsafe {
                    ptr::copy_nonoverlapping(derivatives.as_ptr(), gradient, derivatives.len())
                };
            }
            unsafe { output.write(info) };
            0
        }
        Err(error) => error as i32,
    }
}
