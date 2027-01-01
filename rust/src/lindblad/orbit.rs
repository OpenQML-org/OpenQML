use super::Error;
use crate::{
    ffi::{buffer, filled, reserved},
    pauli_words::{anticommutes, diagonal, fingerprint, xor_words_into, WordArena},
};

const ALIAS_MIN_DEGREE: usize = 32;

#[repr(C)]
pub struct Model {
    terms: *const u64,
    coefficients: *const f64,
    decay: *const f64,
    initial: *const u64,
    term_count: usize,
    wires: usize,
    row_limit: usize,
}

#[repr(C)]
pub struct BuiltOrbit {
    orbit: *mut Orbit,
    rows: usize,
    growth: f64,
}

#[repr(C)]
pub struct OrbitCsr {
    offsets: *const usize,
    targets: *const usize,
    signs: *const i8,
    cumulative: *const f64,
    potential: *const f64,
    moments: *const f64,
    edges: usize,
}

#[derive(Clone, Copy)]
struct Alias {
    probability: f64,
    other: usize,
}

pub struct Orbit {
    pub(super) offsets: Vec<usize>,
    pub(super) targets: Vec<usize>,
    pub(super) signs: Vec<i8>,
    pub(super) cumulative: Vec<f64>,
    pub(super) potential: Vec<f64>,
    pub(super) moments: Vec<f64>,
    pub(super) max_intensity: f64,
    pub(super) growth: f64,
    words: Vec<u64>,
    aliases: Vec<Alias>,
    alias_starts: Vec<Option<usize>>,
}

impl Orbit {
    fn empty() -> Self {
        Self {
            offsets: vec![0],
            targets: Vec::new(),
            signs: Vec::new(),
            cumulative: Vec::new(),
            potential: Vec::new(),
            moments: Vec::new(),
            max_intensity: 0.0,
            growth: 0.0,
            words: Vec::new(),
            aliases: Vec::new(),
            alias_starts: Vec::new(),
        }
    }

    pub(super) fn rows(&self) -> usize {
        self.moments.len()
    }

    pub(super) fn edge(&self, row: usize, sample: f64, total: f64) -> usize {
        let start = self.offsets[row];
        let end = self.offsets[row + 1];
        if let Some(alias) = self.alias_starts[row] {
            let degree = end - start;
            let position = sample * degree as f64;
            let slot = (position as usize).min(degree - 1);
            let entry = self.aliases[alias + slot];
            start
                + if position - (slot as f64) < entry.probability {
                    slot
                } else {
                    entry.other
                }
        } else {
            let draw = sample * total;
            let edge = self.cumulative[start..end].partition_point(|&r| r <= draw);
            start + edge.min(end - start - 1)
        }
    }

    fn push_edge(&mut self, target: usize, sign: i8, cumulative: f64) -> Result<(), Error> {
        self.targets.try_reserve(1).map_err(|_| Error::OrbitLimit)?;
        self.signs.try_reserve(1).map_err(|_| Error::OrbitLimit)?;
        self.cumulative
            .try_reserve(1)
            .map_err(|_| Error::OrbitLimit)?;
        self.targets.push(target);
        self.signs.push(sign);
        self.cumulative.push(cumulative);
        Ok(())
    }

    fn finish_row(
        &mut self,
        potential: f64,
        moment: f64,
        work: &mut AliasBuilder,
    ) -> Result<(), Error> {
        let start = self.offsets.last().copied().unwrap_or(0);
        let end = self.targets.len();
        let cumulative = &self.cumulative[start..end];
        let total = cumulative.last().copied().unwrap_or(0.0);
        if !total.is_finite() || !potential.is_finite() {
            return Err(Error::NonFinite);
        }
        self.alias_starts
            .try_reserve(1)
            .map_err(|_| Error::OrbitLimit)?;
        self.offsets.try_reserve(1).map_err(|_| Error::OrbitLimit)?;
        self.potential
            .try_reserve(1)
            .map_err(|_| Error::OrbitLimit)?;
        self.moments.try_reserve(1).map_err(|_| Error::OrbitLimit)?;
        if cumulative.len() >= ALIAS_MIN_DEGREE {
            let first = self.aliases.len();
            let size = first
                .checked_add(cumulative.len())
                .ok_or(Error::OrbitLimit)?;
            self.aliases
                .try_reserve(cumulative.len())
                .map_err(|_| Error::OrbitLimit)?;
            self.aliases.resize(
                size,
                Alias {
                    probability: 1.0,
                    other: 0,
                },
            );
            work.build(cumulative, total, &mut self.aliases[first..])?;
            self.alias_starts.push(Some(first));
        } else {
            self.alias_starts.push(None);
        }
        self.offsets.push(end);
        self.potential.push(potential);
        self.moments.push(moment);
        self.max_intensity = self.max_intensity.max(total);
        self.growth = self.growth.max(potential);
        Ok(())
    }
}

#[derive(Default)]
struct AliasBuilder {
    masses: Vec<f64>,
    low: Vec<usize>,
    high: Vec<usize>,
}

impl AliasBuilder {
    fn build(
        &mut self,
        cumulative: &[f64],
        total: f64,
        aliases: &mut [Alias],
    ) -> Result<(), Error> {
        self.low.clear();
        self.high.clear();
        self.masses.clear();
        self.masses
            .try_reserve(cumulative.len())
            .map_err(|_| Error::OrbitLimit)?;
        self.low
            .try_reserve(cumulative.len())
            .map_err(|_| Error::OrbitLimit)?;
        self.high
            .try_reserve(cumulative.len())
            .map_err(|_| Error::OrbitLimit)?;
        let scale = cumulative.len() as f64;
        let mut previous = 0.0;
        for (index, &prefix) in cumulative.iter().enumerate() {
            let mass = ((prefix - previous) / total) * scale;
            previous = prefix;
            self.masses.push(mass);
            if mass < 1.0 {
                self.low.push(index);
            } else {
                self.high.push(index);
            }
        }
        while let (Some(&small), Some(&large)) = (self.low.last(), self.high.last()) {
            self.low.pop();
            self.high.pop();
            let probability = self.masses[small].clamp(0.0, 1.0);
            aliases[small] = Alias {
                probability,
                other: large,
            };
            self.masses[large] -= 1.0 - probability;
            if self.masses[large] < 1.0 {
                self.low.push(large);
            } else {
                self.high.push(large);
            }
        }
        // Columns left over after roundoff keep unit probability.
        Ok(())
    }
}

#[derive(Default)]
struct Sum {
    total: f64,
    residue: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let next = self.total + value;
        self.residue += if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.total = next;
    }

    fn value(&self) -> f64 {
        self.total + self.residue
    }
}

pub(super) fn decay_rate(word: &[u64], local: &[f64]) -> f64 {
    let mut rate = Sum::default();
    for (block, masks) in word.chunks_exact(2).enumerate() {
        let (x, z) = (masks[0], masks[1]);
        let mut active = x | z;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            let axis = ((x >> bit) & 1) as usize | ((((z >> bit) & 1) as usize) << 1);
            rate.add(local[(64 * block + bit) * 4 + axis]);
            active &= active - 1;
        }
    }
    rate.value()
}

pub(super) fn transition_sign(word: &[u64], generator: &[u64], generator_phase: u32) -> Option<i8> {
    if !anticommutes(word, generator) {
        return None;
    }
    let mut phase = generator_phase.wrapping_add(1);
    for (p, g) in word.chunks_exact(2).zip(generator.chunks_exact(2)) {
        phase = phase
            .wrapping_add((p[0] & p[1]).count_ones())
            .wrapping_add(2 * (g[1] & p[0]).count_ones())
            .wrapping_sub(((p[0] ^ g[0]) & (p[1] ^ g[1])).count_ones());
    }
    Some(if phase % 4 == 0 { 1 } else { -1 })
}

pub(super) fn compile(
    terms: &[u64],
    coefficients: &[f64],
    local: &[f64],
    seed: &[u64],
    limit: usize,
) -> Result<Orbit, Error> {
    let stride = seed.len();
    let mut arena = WordArena::new(stride, limit.min(16)).ok_or(Error::OrbitLimit)?;
    arena
        .push(seed, fingerprint(seed))
        .ok_or(Error::OrbitLimit)?;
    let mut orbit = Orbit::empty();
    let mut alias_work = AliasBuilder::default();
    let mut partner = filled(stride, 0_u64).ok_or(Error::OrbitLimit)?;
    let mut phases = reserved(coefficients.len()).ok_or(Error::OrbitLimit)?;
    phases.extend(terms.chunks_exact(stride).map(|word| {
        word.chunks_exact(2).fold(0_u32, |phase, pair| {
            phase.wrapping_add((pair[0] & pair[1]).count_ones())
        })
    }));
    let mut row = 0;
    while row < arena.len() {
        let mut cumulative = 0.0;
        let mut coherent = Sum::default();
        for ((generator, &coefficient), &phase) in
            terms.chunks_exact(stride).zip(coefficients).zip(&phases)
        {
            let word = arena.word(row);
            let Some(sign) = transition_sign(word, generator, phase) else {
                continue;
            };
            let hash = xor_words_into(word, generator, &mut partner);
            let target = match arena.find(&partner, hash) {
                Some(index) => index,
                None => {
                    if arena.len() == limit {
                        return Err(Error::OrbitLimit);
                    }
                    arena.push(&partner, hash).ok_or(Error::OrbitLimit)?
                }
            };
            let magnitude = 2.0 * coefficient.abs();
            coherent.add(magnitude);
            cumulative += magnitude;
            orbit.push_edge(
                target,
                if coefficient > 0.0 { sign } else { -sign },
                cumulative,
            )?;
        }
        let word = arena.word(row);
        let coherent = coherent.value();
        let decay = decay_rate(word, local);
        if !coherent.is_finite() || !decay.is_finite() {
            return Err(Error::NonFinite);
        }
        let flip = 0.5 * (decay - coherent).max(0.0);
        if flip > 0.0 {
            orbit.push_edge(row, -1, cumulative + flip)?;
        }
        orbit.finish_row(
            (coherent - decay).max(0.0),
            f64::from(u8::from(diagonal(word))),
            &mut alias_work,
        )?;
        row += 1;
    }
    orbit.words = arena.into_blocks();
    Ok(orbit)
}

/// Build an owned native trajectory orbit from initialized input arrays.
/// The returned handle must be released once after all readers are done.
#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_compile(
    model: *const Model,
    output: *mut BuiltOrbit,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if model.is_null() || !model.is_aligned() || output.is_null() || !output.is_aligned() {
            return Error::BadInput as i32;
        }
        let model = unsafe { &*model };
        let result = (|| {
            let blocks = model.wires.div_ceil(64);
            if model.wires == 0 || model.row_limit == 0 {
                return Err(Error::BadInput);
            }
            let stride = blocks.checked_mul(2).ok_or(Error::BadInput)?;
            let words = stride
                .checked_mul(model.term_count)
                .ok_or(Error::BadInput)?;
            let local = model.wires.checked_mul(4).ok_or(Error::BadInput)?;
            let (terms, coefficients, decay, seed) = unsafe {
                (
                    buffer(model.terms, words).ok_or(Error::BadInput)?,
                    buffer(model.coefficients, model.term_count).ok_or(Error::BadInput)?,
                    buffer(model.decay, local).ok_or(Error::BadInput)?,
                    buffer(model.initial, stride).ok_or(Error::BadInput)?,
                )
            };
            if coefficients.iter().any(|&c| !c.is_finite() || c == 0.0)
                || decay.iter().any(|&d| !d.is_finite() || d < 0.0)
            {
                return Err(Error::BadInput);
            }
            let tail = model.wires % 64;
            if tail != 0 {
                let mask = !((1_u64 << tail) - 1);
                if terms
                    .chunks_exact(stride)
                    .chain(std::iter::once(seed))
                    .any(|word| (word[stride - 1] | word[stride - 2]) & mask != 0)
                {
                    return Err(Error::BadInput);
                }
            }
            compile(terms, coefficients, decay, seed, model.row_limit)
        })();
        match result {
            Ok(orbit) => {
                let info = BuiltOrbit {
                    rows: orbit.rows(),
                    growth: orbit.growth,
                    orbit: Box::into_raw(Box::new(orbit)),
                };
                unsafe { output.write(info) };
                0
            }
            Err(error) => error as i32,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_orbit_words(orbit: *const Orbit) -> *const u64 {
    crate::ffi::catch_panic(std::ptr::null(), || {
        if orbit.is_null() || !orbit.is_aligned() {
            return std::ptr::null();
        }
        unsafe { &*orbit }.words.as_ptr()
    })
}

/// Borrow immutable CSR buffers for the lifetime of the native orbit.
#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_orbit_csr(
    orbit: *const Orbit,
    output: *mut OrbitCsr,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if orbit.is_null() || !orbit.is_aligned() || output.is_null() || !output.is_aligned() {
            return Error::BadInput as i32;
        }
        let orbit = unsafe { &*orbit };
        unsafe {
            output.write(OrbitCsr {
                offsets: orbit.offsets.as_ptr(),
                targets: orbit.targets.as_ptr(),
                signs: orbit.signs.as_ptr(),
                cumulative: orbit.cumulative.as_ptr(),
                potential: orbit.potential.as_ptr(),
                moments: orbit.moments.as_ptr(),
                edges: orbit.targets.len(),
            });
        }
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_orbit_drop(orbit: *mut Orbit) {
    crate::ffi::catch_panic((), || {
        if !orbit.is_null() && orbit.is_aligned() {
            drop(unsafe { Box::from_raw(orbit) });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_degree_alias_columns_preserve_probabilities_including_zero_masses() {
        let weights: Vec<_> = (0..41)
            .map(|i| if i % 5 == 0 { 0.0 } else { f64::from(i) / 3.0 })
            .collect();
        let mut sum = 0.0;
        let cumulative: Vec<_> = weights
            .iter()
            .map(|weight| {
                sum += weight;
                sum
            })
            .collect();
        let mut aliases = vec![
            Alias {
                probability: 1.0,
                other: 0
            };
            weights.len()
        ];
        assert!(AliasBuilder::default()
            .build(&cumulative, sum, &mut aliases)
            .is_ok());
        let mut recovered = vec![0.0; weights.len()];
        for (slot, entry) in aliases.iter().enumerate() {
            recovered[slot] += entry.probability;
            recovered[entry.other] += 1.0 - entry.probability;
        }
        for (&actual, &expected) in recovered.iter().zip(&weights) {
            assert!((actual / weights.len() as f64 - expected / sum).abs() < 1e-14);
        }
    }
}
