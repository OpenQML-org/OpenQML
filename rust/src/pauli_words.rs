//! Multiword Pauli masks and an index into a single contiguous word arena.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    mem::size_of,
};

const MISSING: usize = usize::MAX;

#[derive(Default)]
struct FingerprintHasher(u64);

impl Hasher for FingerprintHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.rotate_left(5).wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from(byte);
        }
    }

    fn write_u64(&mut self, fingerprint: u64) {
        self.0 = fingerprint;
    }
}

pub(crate) fn fingerprint(word: &[u64]) -> u64 {
    let mut sum = 0x9e3779b97f4a7c15_u64;
    for &block in word {
        sum = (sum.rotate_left(16) ^ block).wrapping_mul(0xa24baed4963ee407);
    }
    sum ^ (sum >> 32)
}

pub(crate) fn digit(word: &[u64], wire: usize) -> usize {
    let offset = (wire / 64) * 2;
    let shift = wire % 64;
    (((word[offset] >> shift) & 1) | (((word[offset + 1] >> shift) & 1) << 1)) as usize
}

pub(crate) fn xor_digits(word: &mut [u64], wires: &[usize], digits: &[usize]) {
    for (&wire, &digit) in wires.iter().zip(digits) {
        let offset = (wire / 64) * 2;
        let shift = wire % 64;
        word[offset] ^= ((digit & 1) as u64) << shift;
        word[offset + 1] ^= ((digit >> 1) as u64) << shift;
    }
}

pub(crate) fn diagonal(word: &[u64]) -> bool {
    word.iter().step_by(2).all(|&x| x == 0)
}

pub(crate) fn anticommutes(a: &[u64], b: &[u64]) -> bool {
    a.chunks_exact(2)
        .zip(b.chunks_exact(2))
        .fold(0, |parity, (a, b)| parity ^ (a[0] & b[1]) ^ (a[1] & b[0]))
        .count_ones()
        & 1
        != 0
}

pub(crate) struct WordArena {
    stride: usize,
    blocks: Vec<u64>,
    chains: Vec<usize>,
    positions: HashMap<u64, usize, BuildHasherDefault<FingerprintHasher>>,
    indexed: bool,
}

impl WordArena {
    pub(crate) fn new(stride: usize, capacity: usize) -> Self {
        let capacity = capacity.min(isize::MAX as usize / size_of::<u64>() / stride);
        Self {
            stride,
            blocks: Vec::with_capacity(stride * capacity),
            chains: Vec::with_capacity(capacity),
            positions: HashMap::with_capacity_and_hasher(capacity, BuildHasherDefault::default()),
            indexed: true,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.blocks.len() / self.stride
    }

    pub(crate) fn into_blocks(self) -> Vec<u64> {
        self.blocks
    }

    pub(crate) fn word(&self, index: usize) -> &[u64] {
        &self.blocks[index * self.stride..(index + 1) * self.stride]
    }

    pub(crate) fn for_each_mut(&mut self, mut act: impl FnMut(usize, &mut [u64])) {
        self.indexed = false;
        for (index, word) in self.blocks.chunks_exact_mut(self.stride).enumerate() {
            act(index, word);
        }
    }

    pub(crate) fn retain_prefix_word(&mut self, from: usize, to: usize) {
        self.indexed = false;
        self.blocks.copy_within(
            from * self.stride..(from + 1) * self.stride,
            to * self.stride,
        );
    }

    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.chains.clear();
        self.positions.clear();
        self.indexed = true;
    }

    pub(crate) fn ensure_index(&mut self) {
        if !self.indexed {
            self.chains.clear();
            self.positions.clear();
            for (index, word) in self.blocks.chunks_exact(self.stride).enumerate() {
                let previous = self
                    .positions
                    .insert(fingerprint(word), index)
                    .unwrap_or(MISSING);
                self.chains.push(previous);
            }
            self.indexed = true;
        }
    }

    pub(crate) fn find(&self, word: &[u64], hash: u64) -> Option<usize> {
        let mut index = *self.positions.get(&hash)?;
        while index != MISSING {
            if self.word(index) == word {
                return Some(index);
            }
            index = self.chains[index];
        }
        None
    }

    pub(crate) fn push(&mut self, word: &[u64], hash: u64) -> usize {
        let index = self.len();
        self.blocks.extend_from_slice(word);
        self.chains
            .push(self.positions.insert(hash, index).unwrap_or(MISSING));
        index
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        if self.indexed {
            for index in (len..self.chains.len()).rev() {
                let hash = fingerprint(self.word(index));
                match self.chains[index] {
                    MISSING => {
                        self.positions.remove(&hash);
                    }
                    previous => {
                        self.positions.insert(hash, previous);
                    }
                }
            }
        }
        self.blocks.truncate(len * self.stride);
        self.chains.truncate(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_masks_with_equal_fingerprints_keep_their_own_indices() {
        let mut arena = WordArena::new(2, 2);
        arena.push(&[1, 2], 13);
        arena.push(&[3, 4], 13);
        assert_eq!(arena.find(&[1, 2], 13), Some(0));
        assert_eq!(arena.find(&[3, 4], 13), Some(1));
        assert_eq!(arena.find(&[1, 4], 13), None);
        arena.for_each_mut(|_, word| word[0] ^= 1);
        arena.ensure_index();
        assert_eq!(arena.find(&[0, 2], fingerprint(&[0, 2])), Some(0));
        arena.truncate(1);
        assert_eq!(arena.find(&[2, 4], fingerprint(&[2, 4])), None);
    }
}
