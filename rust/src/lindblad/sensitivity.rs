//! Closed Pauli support for the primal flow and one tangent insertion.

use super::orbit::{decay_rate, transition_sign};
use crate::{
    ffi::{buffer, filled},
    pauli_words::{fingerprint, xor_words_into, WordArena},
};

#[repr(C)]
pub struct Input {
    terms: *const u64,
    weights: *const [f64; 2],
    decay: *const f64,
    decay_direction: *const f64,
    seed: *const u64,
    term_count: usize,
    wires: usize,
    row_limit: usize,
    edge_limit: usize,
    work_limit: usize,
}

#[repr(C)]
pub struct Output {
    handle: *mut Graph,
    labels: *const u64,
    base_offsets: *const usize,
    base_targets: *const i32,
    base_values: *const f64,
    tangent_offsets: *const usize,
    tangent_targets: *const i32,
    tangent_values: *const f64,
    rows: usize,
    base_rows: usize,
    base_edges: usize,
    tangent_edges: usize,
    work: usize,
}

struct Csr {
    offsets: Vec<usize>,
    targets: Vec<i32>,
    values: Vec<f64>,
}

impl Csr {
    fn new() -> Self {
        Self {
            offsets: vec![0],
            targets: Vec::new(),
            values: Vec::new(),
        }
    }
}

struct Graph {
    labels: Vec<u64>,
    base: Csr,
    tangent: Csr,
}

struct Term<'a> {
    mask: &'a [u64],
    phase: u32,
    weight: f64,
}

struct Builder {
    arena: WordArena,
    partner: Vec<u64>,
    rows_left: usize,
    edges_left: usize,
    work_left: usize,
}

impl Builder {
    fn push_edge(&mut self, row: &mut Csr, target: usize, value: f64) -> Result<(), i32> {
        if !value.is_finite() {
            return Err(3);
        }
        self.edges_left = self.edges_left.checked_sub(1).ok_or(2)?;
        row.targets.try_reserve(1).map_err(|_| 2)?;
        row.values.try_reserve(1).map_err(|_| 2)?;
        row.targets.push(target as i32);
        row.values.push(value);
        Ok(())
    }

    fn build_row(
        &mut self,
        row: usize,
        terms: &[Term],
        decay: &[f64],
        output: &mut Csr,
    ) -> Result<(), i32> {
        let cost = terms
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_mul(self.partner.len()))
            .ok_or(2)?;
        self.work_left = self.work_left.checked_sub(cost).ok_or(2)?;
        let decay = decay_rate(self.arena.word(row), decay);
        if decay != 0.0 {
            self.push_edge(output, row, -decay)?;
        }
        for term in terms {
            let word = self.arena.word(row);
            let Some(sign) = transition_sign(word, term.mask, term.phase) else {
                continue;
            };
            let hash = xor_words_into(word, term.mask, &mut self.partner);
            let target = match self.arena.find(&self.partner, hash) {
                Some(index) => index,
                None => {
                    self.rows_left = self.rows_left.checked_sub(1).ok_or(2)?;
                    self.arena.push(&self.partner, hash).ok_or(2)?
                }
            };
            self.push_edge(output, target, f64::from(sign) * (2.0 * term.weight))?;
        }
        output.offsets.try_reserve(1).map_err(|_| 2)?;
        output.offsets.push(output.targets.len());
        Ok(())
    }
}

unsafe fn compile(model: &Input) -> Result<Output, i32> {
    let stride = 2 * model.wires.div_ceil(64);
    if model.wires == 0 || model.row_limit == 0 || model.row_limit > i32::MAX as usize {
        return Err(1);
    }
    let locals = model.wires.checked_mul(4).ok_or(1)?;
    let (terms, weights, decay, decay_direction, seed) = unsafe {
        (
            buffer(model.terms, stride.checked_mul(model.term_count).ok_or(1)?).ok_or(1)?,
            buffer(model.weights, model.term_count).ok_or(1)?,
            buffer(model.decay, locals).ok_or(1)?,
            buffer(model.decay_direction, locals).ok_or(1)?,
            buffer(model.seed, stride).ok_or(1)?,
        )
    };
    let tail = model.wires % 64;
    if weights.iter().flatten().any(|x| !x.is_finite())
        || decay.iter().any(|x| !(0.0..=f64::MAX).contains(x))
        || decay_direction.iter().any(|x| !x.is_finite())
        || (tail != 0
            && terms
                .chunks_exact(stride)
                .chain(std::iter::once(seed))
                .any(|word| (word[stride - 2] | word[stride - 1]) >> tail != 0))
    {
        return Err(1);
    }
    let mut base_terms = Vec::new();
    let mut tangent_terms = Vec::new();
    for (mask, weight) in terms.chunks_exact(stride).zip(weights) {
        let phase = mask.chunks_exact(2).fold(0_u32, |phase, pair| {
            phase.wrapping_add((pair[0] & pair[1]).count_ones())
        });
        for (&weight, target) in weight.iter().zip([&mut base_terms, &mut tangent_terms]) {
            if weight != 0.0 {
                target.try_reserve(1).map_err(|_| 2)?;
                target.push(Term {
                    mask,
                    phase,
                    weight,
                });
            }
        }
    }
    let mut builder = Builder {
        arena: WordArena::new(stride, model.row_limit.min(16)).ok_or(2)?,
        partner: filled(stride, 0_u64).ok_or(2)?,
        rows_left: model.row_limit - 1,
        edges_left: model.edge_limit,
        work_left: model.work_limit,
    };
    builder.arena.push(seed, fingerprint(seed)).ok_or(2)?;
    let mut base = Csr::new();
    let mut tangent = Csr::new();
    let mut row = 0;
    while row < builder.arena.len() {
        builder.build_row(row, &base_terms, decay, &mut base)?;
        row += 1;
    }
    let base_rows = row;
    for row in 0..base_rows {
        builder.build_row(row, &tangent_terms, decay_direction, &mut tangent)?;
    }
    while row < builder.arena.len() {
        builder.build_row(row, &base_terms, decay, &mut base)?;
        row += 1;
    }
    let graph = Box::new(Graph {
        labels: builder.arena.into_blocks(),
        base,
        tangent,
    });
    Ok(Output {
        labels: graph.labels.as_ptr(),
        base_offsets: graph.base.offsets.as_ptr(),
        base_targets: graph.base.targets.as_ptr(),
        base_values: graph.base.values.as_ptr(),
        tangent_offsets: graph.tangent.offsets.as_ptr(),
        tangent_targets: graph.tangent.targets.as_ptr(),
        tangent_values: graph.tangent.values.as_ptr(),
        rows: row,
        base_rows,
        base_edges: graph.base.targets.len(),
        tangent_edges: graph.tangent.targets.len(),
        work: model.work_limit - builder.work_left,
        handle: Box::into_raw(graph),
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_jvp_compile(
    input: *const Input,
    output: *mut Output,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
            return 1;
        }
        match unsafe { compile(&*input) } {
            Ok(info) => {
                unsafe { output.write(info) };
                0
            }
            Err(status) => status,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_lindblad_jvp_drop(handle: *mut std::ffi::c_void) {
    crate::ffi::catch_panic((), || {
        let object: *mut Graph = handle.cast();
        if !object.is_null() && object.is_aligned() {
            drop(unsafe { Box::from_raw(object) });
        }
    })
}
