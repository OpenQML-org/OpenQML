//! Multiword Pauli masks and an index into a single contiguous word arena.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

use crate::ffi::reserved;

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

// Position-salted, independently mixed contributions allow local Pauli
// updates to change a fingerprint without scanning unrelated wire blocks.
// The arena still compares every candidate mask for exact equality.
fn contribution(index: usize, value: u64) -> u64 {
    if value == 0 {
        return 0;
    }
    let mut x = value ^ (index as u64).wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn fingerprint_seed(len: usize) -> u64 {
    0x9e3779b97f4a7c15 ^ (len as u64).wrapping_mul(0xa24baed4963ee407)
}

pub(crate) fn fingerprint(word: &[u64]) -> u64 {
    word.iter()
        .enumerate()
        .fold(fingerprint_seed(word.len()), |hash, (i, &value)| {
            hash ^ contribution(i, value)
        })
}

/// Materialize an XOR partner and its fingerprint in one traversal.
pub(crate) fn xor_words_into(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let mut hash = fingerprint_seed(out.len());
    for (i, ((target, &a), &b)) in out.iter_mut().zip(a).zip(b).enumerate() {
        *target = a ^ b;
        hash ^= contribution(i, *target);
    }
    hash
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

/// Update only the X/Z words touched by the requested local operation.
pub(crate) fn xor_digits_hashed(
    word: &mut [u64],
    wires: &[usize],
    digits: &[usize],
    mut hash: u64,
) -> u64 {
    for (&wire, &digit) in wires.iter().zip(digits) {
        let offset = (wire / 64) * 2;
        let shift = wire % 64;
        for (index, mask) in [
            (offset, ((digit & 1) as u64) << shift),
            (offset + 1, ((digit >> 1) as u64) << shift),
        ] {
            if mask != 0 {
                hash ^= contribution(index, word[index]);
                word[index] ^= mask;
                hash ^= contribution(index, word[index]);
            }
        }
    }
    hash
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn symplectic_neon(a: &[u64], b: &[u64]) -> u64 {
    use std::arch::aarch64::*;
    let end = a.len().min(b.len()) / 2 * 2;
    let mut accum = vdupq_n_u64(0);
    for i in (0..end).step_by(2) {
        let va = unsafe { vld1q_u64(a.as_ptr().add(i)) };
        let vb = unsafe { vld1q_u64(b.as_ptr().add(i)) };
        accum = veorq_u64(accum, vandq_u64(va, vextq_u64::<1>(vb, vb)));
    }
    vgetq_lane_u64::<0>(accum) ^ vgetq_lane_u64::<1>(accum)
}

pub(crate) fn anticommutes(a: &[u64], b: &[u64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // Runtime feature detection is required for portable wheels.
        return unsafe { symplectic_avx2(a, b) }.count_ones() & 1 != 0;
    }
    #[cfg(target_arch = "aarch64")]
    if a.len().min(b.len()) >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { symplectic_neon(a, b) }.count_ones() & 1 != 0;
    }
    symplectic_scalar(a, b).count_ones() & 1 != 0
}

pub(crate) struct WordArena {
    stride: usize,
    blocks: Vec<u64>,
    chains: Vec<usize>,
    hashes: Vec<u64>,
    positions: HashMap<u64, usize, BuildHasherDefault<FingerprintHasher>>,
    indexed: bool,
}

impl WordArena {
    pub(crate) fn new(stride: usize, capacity: usize) -> Option<Self> {
        if stride == 0 {
            return None;
        }
        let blocks = reserved(stride.checked_mul(capacity)?)?;
        let chains = reserved(capacity)?;
        let hashes = reserved(capacity)?;
        let mut positions = HashMap::with_hasher(BuildHasherDefault::default());
        positions.try_reserve(capacity).ok()?;
        Some(Self {
            stride,
            blocks,
            chains,
            hashes,
            positions,
            indexed: true,
        })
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

    pub(crate) fn hash_at(&self, index: usize) -> u64 {
        self.hashes[index]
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
        self.hashes.clear();
        self.positions.clear();
        self.indexed = true;
    }

    pub(crate) fn ensure_index(&mut self) -> Option<()> {
        if !self.indexed {
            self.chains.clear();
            self.hashes.clear();
            self.positions.clear();
            let rows = self.len();
            self.chains.try_reserve(rows).ok()?;
            self.hashes.try_reserve(rows).ok()?;
            self.positions.try_reserve(rows).ok()?;
            for (index, word) in self.blocks.chunks_exact(self.stride).enumerate() {
                let hash = fingerprint(word);
                let previous = self.positions.insert(hash, index).unwrap_or(MISSING);
                self.chains.push(previous);
                self.hashes.push(hash);
            }
            self.indexed = true;
        }
        Some(())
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

    pub(crate) fn push(&mut self, word: &[u64], hash: u64) -> Option<usize> {
        if word.len() != self.stride || !self.indexed {
            return None;
        }
        // Reserve all backing stores before modifying any logical length.
        self.blocks.try_reserve(word.len()).ok()?;
        self.chains.try_reserve(1).ok()?;
        self.hashes.try_reserve(1).ok()?;
        self.positions.try_reserve(1).ok()?;
        let index = self.len();
        self.blocks.extend_from_slice(word);
        self.chains
            .push(self.positions.insert(hash, index).unwrap_or(MISSING));
        self.hashes.push(hash);
        Some(index)
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        if self.indexed {
            for index in (len..self.chains.len()).rev() {
                let hash = self.hash_at(index);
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
        self.hashes.truncate(len);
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
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                assert_eq!(unsafe { symplectic_neon(&a, &b) }, expected);
            }
        }
    }

    #[test]
    fn distinct_masks_with_equal_fingerprints_keep_their_own_indices() {
        let mut arena = WordArena::new(2, 2).unwrap();
        arena.push(&[1, 2], 13).unwrap();
        arena.push(&[3, 4], 13).unwrap();
        assert_eq!(arena.find(&[1, 2], 13), Some(0));
        assert_eq!(arena.find(&[3, 4], 13), Some(1));
        assert_eq!(arena.find(&[1, 4], 13), None);
        arena.for_each_mut(|_, word| word[0] ^= 1);
        arena.ensure_index().unwrap();
        assert_eq!(arena.find(&[0, 2], fingerprint(&[0, 2])), Some(0));
        arena.truncate(1);
        assert_eq!(arena.find(&[2, 4], fingerprint(&[2, 4])), None);
    }

    #[test]
    fn local_updates_and_fused_xor_match_full_fingerprints() {
        for blocks in [1, 2, 3, 17, 65] {
            let mut word: Vec<u64> = (0..2 * blocks)
                .map(|i| (i as u64).wrapping_mul(0xe7037ed1a0b428db))
                .collect();
            let mut hash = fingerprint(&word);
            let width = blocks * 64;
            for wire in 0..width {
                let other = (wire + 63) % width;
                hash = xor_digits_hashed(&mut word, &[wire, other], &[1, 3], hash);
                assert_eq!(hash, fingerprint(&word));
            }
            let mask = vec![u64::MAX; word.len()];
            let mut out = vec![0; word.len()];
            let result = xor_words_into(&word, &mask, &mut out);
            assert_eq!(result, fingerprint(&out));
            assert!(out.iter().zip(&word).all(|(&a, &b)| a == !b));
        }
    }

    #[test]
    fn capacity_overflow_is_rejected_and_collision_chains_survive_truncation() {
        assert!(WordArena::new(0, 1).is_none());
        assert!(WordArena::new(2, usize::MAX).is_none());
        let mut arena = WordArena::new(2, 0).unwrap();
        assert!(arena.push(&[1], 17).is_none());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.push(&[1, 2], 17), Some(0));
        assert_eq!(arena.push(&[3, 4], 17), Some(1));
        arena.truncate(1);
        assert_eq!(arena.find(&[1, 2], 17), Some(0));
        assert_eq!(arena.find(&[3, 4], 17), None);
    }
}
