//! Contiguous multiword basis and frontier for sparse BARK projection.

use crate::{
    ffi::{buffer, buffer_mut, filled},
    pauli_words::{fingerprint, xor_words_into, WordArena},
};

#[repr(C)]
pub struct Input {
    diagonal_masks: *const u64,
    diagonal_values: *const f64,
    flips: *const u64,
    phase_masks: *const u64,
    phase_values: *const [f64; 2],
    group_offsets: *const usize,
    seeds: *const u64,
    blocks: usize,
    diagonal_count: usize,
    groups: usize,
    terms: usize,
    seed_count: usize,
    limit: usize,
    time: f64,
}

#[repr(C)]
pub struct Output {
    basis: *mut u64,
    diagonal: *mut f64,
    offsets: *mut usize,
    targets: *mut isize,
    couplings: *mut [f64; 2],
    count: usize,
}

struct Model<'a> {
    diagonal_masks: &'a [u64],
    diagonal_values: &'a [f64],
    flips: &'a [u64],
    phase_masks: &'a [u64],
    phase_values: &'a [[f64; 2]],
    group_offsets: &'a [usize],
    blocks: usize,
    time: f64,
}

fn odd(a: &[u64], b: &[u64]) -> bool {
    a.iter()
        .zip(b)
        .fold(0, |parity, (x, z)| parity ^ (x & z))
        .count_ones()
        & 1
        != 0
}

impl Model<'_> {
    fn diagonal(&self, state: &[u64]) -> f64 {
        let (mut sum, mut correction) = (0.0_f64, 0.0);
        for (mask, &coefficient) in self
            .diagonal_masks
            .chunks_exact(self.blocks)
            .zip(self.diagonal_values)
        {
            let v = if odd(state, mask) {
                -coefficient
            } else {
                coefficient
            };
            let next = sum + v;
            correction += if sum.abs() >= v.abs() {
                (sum - next) + v
            } else {
                (v - next) + sum
            };
            sum = next;
        }
        sum + correction
    }

    fn coupling(&self, state: &[u64], index: usize) -> [f64; 2] {
        let a = self.group_offsets[index];
        let b = self.group_offsets[index + 1];
        let mut result = [0.0, 0.0];
        for (mask, value) in self.phase_masks[a * self.blocks..b * self.blocks]
            .chunks_exact(self.blocks)
            .zip(&self.phase_values[a..b])
        {
            if odd(state, mask) {
                result[0] -= value[0];
                result[1] -= value[1];
            } else {
                result[0] += value[0];
                result[1] += value[1];
            }
        }
        result
    }
}

fn score(magnitude: f64, delta: f64, time: f64) -> f64 {
    let beta = 2.0 * magnitude;
    let omega = beta.hypot(delta);
    let t = (0.5 * time * omega).tanh();
    let scaled_beta = beta / omega;
    let scaled_delta = delta / omega;
    let diagonal = if delta >= 0.0 {
        1.0 + t * scaled_delta
    } else {
        (1.0 - t) + t * scaled_beta.powi(2) / (1.0 - scaled_delta)
    };
    let transfer = scaled_beta * t;
    let norm = diagonal.hypot(transfer);
    if norm == 0.0 {
        1.0
    } else {
        (transfer / norm).powi(2)
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    state: usize,
    score: f64,
}

impl Candidate {
    fn ahead(self, other: Self, words: &WordArena) -> bool {
        self.score > other.score
            || (self.score == other.score
                && words
                    .word(self.state)
                    .iter()
                    .rev()
                    .cmp(words.word(other.state).iter().rev())
                    .is_lt())
    }
}

#[derive(Default)]
struct Frontier(Vec<Candidate>);

impl Frontier {
    fn push(&mut self, candidate: Candidate, words: &WordArena) -> Result<(), i32> {
        self.0.try_reserve(1).map_err(|_| 2)?;
        self.0.push(candidate);
        let mut i = self.0.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !candidate.ahead(self.0[parent], words) {
                break;
            }
            self.0.swap(i, parent);
            i = parent;
        }
        Ok(())
    }

    fn pop(&mut self, words: &WordArena) -> Option<Candidate> {
        if self.0.is_empty() {
            return None;
        }
        let first = self.0.swap_remove(0);
        let mut i = 0;
        while i < self.0.len() / 2 {
            let left = 2 * i + 1;
            let right = left + 1;
            let child = if right < self.0.len() && self.0[right].ahead(self.0[left], words) {
                right
            } else {
                left
            };
            if !self.0[child].ahead(self.0[i], words) {
                break;
            }
            self.0.swap(child, i);
            i = child;
        }
        Some(first)
    }
}

struct State {
    diagonal: f64,
    best: f64,
    rank: Option<usize>,
}

struct Search<'a> {
    model: Model<'a>,
    words: WordArena,
    states: Vec<State>,
    basis: Vec<usize>,
    frontier: Frontier,
    scratch: Vec<u64>,
    anchor: f64,
}

struct Projection<'a> {
    basis: &'a mut [u64],
    diagonal: &'a mut [f64],
    offsets: &'a mut [usize],
    targets: &'a mut [isize],
    couplings: &'a mut [[f64; 2]],
    used: usize,
}

impl Search<'_> {
    fn intern(&mut self, hash: u64) -> Result<usize, i32> {
        if let Some(index) = self.words.find(&self.scratch, hash) {
            return Ok(index);
        }
        let diagonal = self.model.diagonal(&self.scratch);
        if !diagonal.is_finite() {
            return Err(3);
        }
        self.states.try_reserve(1).map_err(|_| 2)?;
        let index = self.words.push(&self.scratch, hash).ok_or(2)?;
        self.states.push(State {
            diagonal,
            best: -1.0,
            rank: None,
        });
        Ok(index)
    }

    fn push_basis(&mut self, state: usize) -> Result<(), i32> {
        self.basis.try_reserve(1).map_err(|_| 2)?;
        self.anchor = self.anchor.min(self.states[state].diagonal);
        self.states[state].rank = Some(self.basis.len());
        self.basis.push(state);
        Ok(())
    }

    fn project_column(
        &mut self,
        state: usize,
        rank: usize,
        limit: usize,
        output: &mut Projection,
    ) -> Result<(), i32> {
        let blocks = self.model.blocks;
        output.basis[rank * blocks..(rank + 1) * blocks].copy_from_slice(self.words.word(state));
        output.diagonal[rank] = self.states[state].diagonal;
        for group in 0..self.model.group_offsets.len() - 1 {
            let word = self.words.word(state);
            let value = self.model.coupling(word, group);
            if value == [0.0, 0.0] {
                continue;
            }
            let magnitude = value[0].hypot(value[1]);
            if !magnitude.is_finite() {
                return Err(3);
            }
            let flip = &self.model.flips[group * blocks..(group + 1) * blocks];
            let hash = xor_words_into(word, flip, &mut self.scratch);
            let other = self.intern(hash)?;
            output.targets[output.used] = other as isize;
            output.couplings[output.used] = value;
            output.used += 1;
            let candidate = &mut self.states[other];
            if self.basis.len() < limit && candidate.rank.is_none() {
                let weight = score(magnitude, candidate.diagonal - self.anchor, self.model.time);
                if !weight.is_finite() {
                    return Err(3);
                }
                if weight > candidate.best {
                    candidate.best = weight;
                    self.frontier.push(
                        Candidate {
                            state: other,
                            score: weight,
                        },
                        &self.words,
                    )?;
                }
            }
        }
        output.offsets[rank + 1] = output.used;
        Ok(())
    }

    fn solve(&mut self, seeds: &[u64], mut output: Projection) -> Result<usize, i32> {
        for seed in seeds.chunks_exact(self.model.blocks) {
            self.scratch.copy_from_slice(seed);
            let state = self.intern(fingerprint(seed))?;
            if self.states[state].rank.is_some() {
                return Err(1);
            }
            self.push_basis(state)?;
        }
        let limit = output.diagonal.len();
        output.offsets[0] = 0;
        for rank in 0..self.basis.len() {
            self.project_column(self.basis[rank], rank, limit, &mut output)?;
        }
        while self.basis.len() < limit {
            let Some(candidate) = self.frontier.pop(&self.words) else {
                break;
            };
            let state = &self.states[candidate.state];
            if state.rank.is_some() || state.best != candidate.score {
                continue;
            }
            let rank = self.basis.len();
            self.push_basis(candidate.state)?;
            self.project_column(candidate.state, rank, limit, &mut output)?;
        }
        for target in &mut output.targets[..output.used] {
            *target = self.states[*target as usize]
                .rank
                .map_or(-1 - *target, |rank| rank as isize);
        }
        Ok(self.basis.len())
    }
}

unsafe fn project(input: &Input, output: &mut Output) -> Result<(), i32> {
    let blocks = input.blocks;
    let limit = input.limit;
    if blocks == 0
        || input.seed_count == 0
        || input.seed_count > limit
        || !input.time.is_finite()
        || input.time <= 0.0
    {
        return Err(1);
    }
    let maximum_edges = input.groups.checked_mul(limit).ok_or(1)?;
    if maximum_edges.checked_add(limit).ok_or(1)? > isize::MAX as usize {
        return Err(1);
    }
    let packed = |count: usize| count.checked_mul(blocks).ok_or(1);
    let (model, seeds, projection) = unsafe {
        (
            Model {
                diagonal_masks: buffer(input.diagonal_masks, packed(input.diagonal_count)?)
                    .ok_or(1)?,
                diagonal_values: buffer(input.diagonal_values, input.diagonal_count).ok_or(1)?,
                flips: buffer(input.flips, packed(input.groups)?).ok_or(1)?,
                phase_masks: buffer(input.phase_masks, packed(input.terms)?).ok_or(1)?,
                phase_values: buffer(input.phase_values, input.terms).ok_or(1)?,
                group_offsets: buffer(input.group_offsets, input.groups.checked_add(1).ok_or(1)?)
                    .ok_or(1)?,
                blocks,
                time: input.time,
            },
            buffer(input.seeds, packed(input.seed_count)?).ok_or(1)?,
            Projection {
                basis: buffer_mut(output.basis, packed(limit)?).ok_or(1)?,
                diagonal: buffer_mut(output.diagonal, limit).ok_or(1)?,
                offsets: buffer_mut(output.offsets, limit.checked_add(1).ok_or(1)?).ok_or(1)?,
                targets: buffer_mut(output.targets, maximum_edges).ok_or(1)?,
                couplings: buffer_mut(output.couplings, maximum_edges).ok_or(1)?,
                used: 0,
            },
        )
    };
    if model.group_offsets[0] != 0
        || model.group_offsets.last() != Some(&input.terms)
        || model
            .group_offsets
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        || model
            .diagonal_values
            .iter()
            .chain(model.phase_values.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(1);
    }
    let mut search = Search {
        model,
        words: WordArena::new(blocks, limit.min(512)).ok_or(2)?,
        states: Vec::new(),
        basis: Vec::new(),
        frontier: Frontier::default(),
        scratch: filled(blocks, 0).ok_or(2)?,
        anchor: f64::INFINITY,
    };
    output.count = search.solve(seeds, projection)?;
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn openqml_bitstring_krylov(input: *const Input, output: *mut Output) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
            return 1;
        }
        match unsafe { project(&*input, &mut *output) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}
