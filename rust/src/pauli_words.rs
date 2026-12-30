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

fn symplectic_scalar(a: &[u64], b: &[u64]) -> u64 {
    a.chunks_exact(2)
        .zip(b.chunks_exact(2))
        .fold(0, |parity, (a, b)| parity ^ (a[0] & b[1]) ^ (a[1] & b[0]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn symplectic_avx2(a: &[u64], b: &[u64]) -> u64 {
    use std::arch::x86_64::*;
    let end = a.len().min(b.len()) / 4 * 4;
    let mut accum = _mm256_setzero_si256();
    // Four interleaved words are two independent (X, Z) blocks.
    for i in (0..end).step_by(4) {
        // Bounds are guaranteed by end; the slices need not be aligned.
        let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i).cast()) };
        let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i).cast()) };
        let cross = _mm256_and_si256(va, _mm256_shuffle_epi32::<0x4e>(vb));
        accum = _mm256_xor_si256(accum, cross);
    }
    let mut words = [0u64; 4];
    unsafe { _mm256_storeu_si256(words.as_mut_ptr().cast(), accum) };
    words.into_iter().fold(0, |p, x| p ^ x) ^ symplectic_scalar(&a[end..], &b[end..])
}

pub(crate) fn anticommutes(a: &[u64], b: &[u64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // Runtime feature detection is required for portable wheels.
        return unsafe { symplectic_avx2(a, b) }.count_ones() & 1 != 0;
    }
    symplectic_scalar(a, b).count_ones() & 1 != 0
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
    fn symplectic_parity_matches_scalar_at_every_word_boundary() {
        for blocks in 1..=33 {
            let a: Vec<u64> = (0..2 * blocks)
                .map(|i| (i as u64 + 1).wrapping_mul(0xd6e8feb86659fd93))
                .collect();
            let b: Vec<u64> = a
                .iter()
                .enumerate()
                .map(|(i, x)| x.rotate_left(i as u32 + 1))
                .collect();
            let expected = symplectic_scalar(&a, &b);
            assert_eq!(anticommutes(&a, &b), expected.count_ones() & 1 != 0);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(unsafe { symplectic_avx2(&a, &b) }, expected);
            }
        }
    }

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
