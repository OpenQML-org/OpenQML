//! Indexed Clifford-frame traversal for exact Pauli rotation fusion.

use crate::{
    ffi::{buffer, buffer_mut},
    pauli_state::Gate,
    pauli_words::{digit, xor_digits},
};

type Merge = extern "C" fn(usize, usize, i32) -> i32;

#[repr(C)]
#[derive(Default)]
pub struct Stats {
    fused: usize,
    conjugations: usize,
    work: usize,
}

struct Pass<'a> {
    gates: &'a [Gate],
    keep: &'a mut [u8],
    histories: Vec<Vec<usize>>,
    pauli: Vec<u64>,
    active: Vec<usize>,
    floor: usize,
    rotations: usize,
    max_work: usize,
    stats: Stats,
}

impl Pass<'_> {
    fn predecessor(&mut self, before: usize) -> Result<Option<usize>, i32> {
        let mut candidate = None;
        for &wire in &self.active {
            let history = &self.histories[wire];
            let end = history.partition_point(|&index| index < before);
            self.stats.work = self.stats.work.checked_add(1).ok_or(2)?;
            for &index in history[..end].iter().rev() {
                if index < self.floor || candidate.is_some_and(|last| last >= index) {
                    break;
                }
                if self.keep[index] != 0 {
                    candidate = Some(index);
                    break;
                }
                self.stats.work = self.stats.work.checked_add(1).ok_or(2)?;
                if self.stats.work > self.max_work {
                    return Err(2);
                }
            }
            if self.stats.work > self.max_work {
                return Err(2);
            }
        }
        Ok(candidate)
    }

    fn conjugate(&mut self, gate: &Gate) -> i32 {
        let sign = gate.clifford(&mut self.pauli, &gate.table) as i32;
        for &wire in gate.wires() {
            let position = self.active.iter().position(|&q| q == wire);
            if digit(&self.pauli, wire) == 0 {
                if let Some(i) = position {
                    self.active.swap_remove(i);
                }
            } else if position.is_none() {
                self.active.push(wire);
            }
        }
        self.stats.conjugations += 1;
        sign
    }

    fn reset_pauli(&mut self, rotation: &Gate) {
        for &wire in &self.active {
            let old = digit(&self.pauli, wire);
            xor_digits(&mut self.pauli, &[wire], &[old]);
        }
        self.active.clear();
        self.active.extend_from_slice(rotation.wires());
        let axis = usize::from(rotation.axis);
        xor_digits(&mut self.pauli, rotation.wires(), &[axis, axis]);
    }

    fn target(&mut self, index: usize, incoming: &Gate) -> Result<Option<(usize, i32)>, i32> {
        self.reset_pauli(incoming);
        let mut before = index;
        let mut sign = 1;
        while let Some(candidate) = self.predecessor(before)? {
            let gate = &self.gates[candidate];
            if gate.axis == 0 {
                sign *= self.conjugate(gate);
            } else {
                let axis = usize::from(gate.axis);
                let mut equal = self.active.len() == gate.wires().len();
                let mut odd = false;
                for &wire in gate.wires() {
                    let p = digit(&self.pauli, wire);
                    equal &= p == axis;
                    odd ^= p != 0 && p != axis;
                }
                if equal {
                    return Ok(Some((candidate, sign)));
                }
                if odd {
                    break;
                }
            }
            before = candidate;
        }
        Ok(None)
    }

    fn run(mut self, merge: Merge) -> Result<Stats, i32> {
        for (index, gate) in self.gates.iter().enumerate() {
            if gate.arity == 0 {
                if gate.axis == 0 {
                    self.keep[index] = 1;
                    self.floor = index + 1;
                    self.rotations = 0;
                }
                continue;
            }
            if gate.axis != 0 {
                if self.rotations != 0 {
                    if let Some((target, sign)) = self.target(index, gate)? {
                        match merge(target, index, sign) {
                            0 => {}
                            1 => {
                                self.keep[target] = 0;
                                self.rotations -= 1;
                            }
                            _ => return Err(3),
                        }
                        self.stats.fused += 1;
                        continue;
                    }
                }
                self.rotations += 1;
            }
            for &wire in gate.wires() {
                self.histories[wire].push(index);
            }
            self.keep[index] = 1;
        }
        Ok(self.stats)
    }
}

unsafe fn run(
    gates: *const Gate,
    count: usize,
    wires: usize,
    max_work: usize,
    keep: *mut u8,
    merge: Merge,
) -> Result<Stats, i32> {
    let blocks = wires.div_ceil(64).max(1);
    let gates = unsafe { buffer(gates, count) }.ok_or(1)?;
    let keep = unsafe { buffer_mut(keep, count) }.ok_or(1)?;
    if max_work == 0
        || gates.iter().any(|gate| {
            if gate.arity == 0 {
                gate.axis > 1
            } else {
                gate.inverse(blocks).is_none() || gate.wires().iter().any(|&wire| wire >= wires)
            }
        })
    {
        return Err(1);
    }
    keep.fill(0);
    Pass {
        gates,
        keep,
        histories: vec![Vec::new(); wires],
        pauli: vec![0; 2 * blocks],
        active: Vec::new(),
        floor: 0,
        rotations: 0,
        max_work,
        stats: Stats::default(),
    }
    .run(merge)
}

#[no_mangle]
pub unsafe extern "C" fn openqml_fuse_pauli(
    gates: *const Gate,
    count: usize,
    wires: usize,
    max_work: usize,
    keep: *mut u8,
    merge: Option<Merge>,
    stats: *mut Stats,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if stats.is_null() || !stats.is_aligned() {
            return 1;
        }
        let Some(merge) = merge else {
            return 1;
        };
        match unsafe { run(gates, count, wires, max_work, keep, merge) } {
            Ok(result) => {
                unsafe { stats.write(result) };
                0
            }
            Err(status) => status,
        }
    })
}
