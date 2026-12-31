//! Shared sparse state updates for Pauli propagation and reverse sweeps.

use crate::{
    ffi::{filled, reserved},
    pauli_words::{diagonal, digit, fingerprint, xor_digits, xor_digits_hashed, WordArena},
};

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Gate {
    pub(crate) wires: [usize; 2],
    pub(crate) table: [i8; 16],
    pub(crate) arity: u8,
    pub(crate) axis: u8,
}

impl Gate {
    pub(crate) fn inverse(&self, blocks: usize) -> Option<[i8; 16]> {
        if !(1..=2).contains(&self.arity) || self.axis > 3 {
            return None;
        }
        let wires = self.wires();
        if wires.iter().any(|&q| q / 64 >= blocks) || (wires.len() == 2 && wires[0] == wires[1]) {
            return None;
        }
        let mut inverse = [0; 16];
        if self.axis == 0 {
            let len = 1 << (2 * self.arity);
            for (source, &encoded) in self.table[..len].iter().enumerate() {
                let target = usize::from(encoded.unsigned_abs());
                if target == 0 || target > len || inverse[target - 1] != 0 {
                    return None;
                }
                inverse[target - 1] = encoded.signum() * (source as i8 + 1);
            }
        }
        Some(inverse)
    }

    pub(crate) fn wires(&self) -> &[usize] {
        &self.wires[..usize::from(self.arity)]
    }

    pub(crate) fn clifford(&self, word: &mut [u64], table: &[i8; 16]) -> f64 {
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

    pub(crate) fn partner(
        &self,
        word: &[u64],
        hash: u64,
        partner: &mut [u64],
    ) -> Option<(f64, u64)> {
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
        // For a mask no wider than the maximum number of modified words,
        // a full fingerprint has fewer contributions than an incremental update.
        let hash = if word.len() <= 2 * wires.len() {
            xor_digits(partner, wires, &[axis, axis]);
            fingerprint(partner)
        } else {
            xor_digits_hashed(partner, wires, &[axis, axis], hash)
        };
        let sign = if exponent.rem_euclid(4) == 0 {
            1.0
        } else {
            -1.0
        };
        Some((sign, hash))
    }
}

fn weight_exceeds(word: &[u64], limit: usize) -> bool {
    let mut remaining = limit;
    for pair in word.chunks_exact(2) {
        let count = (pair[0] | pair[1]).count_ones() as usize;
        if count > remaining {
            return true;
        }
        remaining -= count;
    }
    false
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum StateError {
    Support,
    Input,
    NonFinite,
}

#[derive(Default)]
pub(crate) struct Loss {
    pub(crate) l1: f64,
    pub(crate) l2: f64,
    pub(crate) dropped: usize,
}

pub(crate) struct Support {
    pub(crate) words: WordArena,
    pub(crate) values: Vec<f64>,
    pub(crate) adjoints: Vec<f64>,
    partner: Vec<u64>,
    order: Vec<usize>,
}

impl Support {
    pub(crate) fn new(stride: usize, capacity: usize) -> Result<Self, StateError> {
        Ok(Self {
            words: WordArena::new(stride, capacity).ok_or(StateError::Support)?,
            values: reserved(capacity).ok_or(StateError::Support)?,
            adjoints: reserved(capacity).ok_or(StateError::Support)?,
            partner: filled(stride, 0).ok_or(StateError::Support)?,
            order: Vec::new(),
        })
    }

    fn reserve_coefficient(&mut self) -> Result<(), StateError> {
        self.values
            .try_reserve(1)
            .map_err(|_| StateError::Support)?;
        self.adjoints
            .try_reserve(1)
            .map_err(|_| StateError::Support)?;
        Ok(())
    }

    pub(crate) fn clear(&mut self) {
        self.words.clear();
        self.values.clear();
        self.adjoints.clear();
    }

    pub(crate) fn add(
        &mut self,
        word: &[u64],
        value: f64,
        capacity: usize,
    ) -> Result<(), StateError> {
        let hash = fingerprint(word);
        if let Some(index) = self.words.find(word, hash) {
            self.values[index] += value;
        } else {
            if self.values.len() == capacity {
                return Err(StateError::Support);
            }
            self.reserve_coefficient()?;
            self.words.push(word, hash).ok_or(StateError::Support)?;
            self.values.push(value);
            self.adjoints.push(0.0);
        }
        Ok(())
    }

    pub(crate) fn clifford(&mut self, gate: &Gate, table: &[i8; 16]) {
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

    pub(crate) fn forward(
        &mut self,
        gate: &Gate,
        sine: f64,
        cosine: f64,
        capacity: usize,
    ) -> Result<(), StateError> {
        self.words.ensure_index().ok_or(StateError::Support)?;
        for index in 0..self.values.len() {
            let Some((sign, hash)) = gate.partner(
                self.words.word(index),
                self.words.hash_at(index),
                &mut self.partner,
            ) else {
                continue;
            };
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
                    return Err(StateError::Support);
                }
                self.reserve_coefficient()?;
                self.words
                    .push(&self.partner, hash)
                    .ok_or(StateError::Support)?;
                self.values.push(updated);
                self.adjoints.push(0.0);
            }
        }
        Ok(())
    }

    pub(crate) fn backward(
        &mut self,
        gate: &Gate,
        sine: f64,
        cosine: f64,
        original: usize,
    ) -> Result<f64, StateError> {
        self.words.ensure_index().ok_or(StateError::Support)?;
        let mut derivative = 0.0;
        for index in 0..self.values.len() {
            let Some((sign, hash)) = gate.partner(
                self.words.word(index),
                self.words.hash_at(index),
                &mut self.partner,
            ) else {
                continue;
            };
            let other = self
                .words
                .find(&self.partner, hash)
                .ok_or(StateError::Input)?;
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
            return Err(StateError::NonFinite);
        }
        Ok(derivative)
    }

    pub(crate) fn compact_nonzero(&mut self) {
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

    pub(crate) fn prune(
        &mut self,
        tau: f64,
        weight: usize,
        cap: usize,
    ) -> Result<Loss, StateError> {
        let mut loss = Loss::default();
        let mut scale = 0.0;
        let mut square = 0.0;
        let mut record = |v: f64| {
            if v != 0.0 {
                let abs = v.abs();
                loss.dropped += 1;
                loss.l1 += abs;
                if abs > scale {
                    square = 1.0 + square * (scale / abs) * (scale / abs);
                    scale = abs;
                } else {
                    square += (abs / scale) * (abs / scale);
                }
            }
        };
        let mut count = 0;
        for (index, value) in self.values.iter_mut().enumerate() {
            if *value == 0.0 {
                continue;
            }
            if value.abs() < tau
                || (weight != usize::MAX && weight_exceeds(self.words.word(index), weight))
            {
                record(*value);
                *value = 0.0;
            } else {
                count += 1;
            }
        }
        if count > cap {
            self.order.clear();
            self.order
                .try_reserve(count)
                .map_err(|_| StateError::Support)?;
            self.order.extend(
                self.values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v != 0.0).then_some(i)),
            );
            self.order.select_nth_unstable_by(cap, |&a, &b| {
                self.values[b]
                    .abs()
                    .total_cmp(&self.values[a].abs())
                    .then_with(|| a.cmp(&b))
            });
            for &index in &self.order[cap..] {
                record(self.values[index]);
                self.values[index] = 0.0;
            }
        }
        loss.l2 = scale * square.sqrt();
        if count != self.values.len() || count > cap {
            self.compact_nonzero();
        }
        Ok(loss)
    }

    pub(crate) fn seed_adjoint(&mut self) -> f64 {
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
