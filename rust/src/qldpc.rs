//! Shared CSR Tanner graph with independent, bounded message sweeps per syndrome.

use std::{cmp::Reverse, collections::BinaryHeap, thread};

use crate::ffi::{buffer, buffer_mut, filled, reserved};

const MESSAGE_CAP: f64 = 50.0;
const TANH_CAP: f64 = 18.0;
const PRODUCT_CAP: f64 = 1.0 - 1e-12;

#[repr(C)]
pub struct Input {
    check_offsets: *const usize,
    variables: *const usize,
    syndromes: *const u8,
    prior: *const f64,
    checks: usize,
    edges: usize,
    bits: usize,
    shots: usize,
    iterations: usize,
    workers: usize,
    scale: f64,
    sum_product: u8,
}

#[repr(C)]
pub struct Output {
    hard: *mut u8,
    posterior: *mut f64,
    iterations: *mut usize,
    converged: *mut u8,
}

#[repr(C)]
pub struct RelayInput {
    strengths: *const f64,
    iterations: *const usize,
    legs: usize,
    solutions: usize,
}

struct Relay<'a> {
    strengths: &'a [f64],
    iterations: &'a [usize],
    solutions: usize,
}

struct Graph<'a> {
    offsets: &'a [usize],
    variables: &'a [usize],
    prior: &'a [f64],
    max_degree: usize,
    iterations: usize,
    scale: f64,
    sum_product: bool,
    relay: Option<Relay<'a>>,
}

struct Messages {
    incoming: Vec<f64>,
    outgoing: Vec<f64>,
    prefixes: Vec<f64>,
    factors: Vec<f64>,
    best_hard: Vec<u8>,
    best_post: Vec<f64>,
}

fn min_sum(incoming: &[f64], outgoing: &mut [f64], sign: f64, scale: f64) {
    let mut negative = sign < 0.0;
    let (mut minimum, mut second) = (f64::INFINITY, f64::INFINITY);
    let mut first = 0;
    for (edge, &message) in incoming.iter().enumerate() {
        negative ^= message < 0.0;
        let magnitude = message.abs();
        if magnitude < minimum {
            second = minimum;
            minimum = magnitude;
            first = edge;
        } else {
            second = second.min(magnitude);
        }
    }
    for (edge, (&message, output)) in incoming.iter().zip(outgoing).enumerate() {
        let signed_scale = if negative ^ (message < 0.0) {
            -scale
        } else {
            scale
        };
        *output = signed_scale * if edge == first { second } else { minimum };
    }
}

fn sum_product(
    incoming: &[f64],
    outgoing: &mut [f64],
    sign: f64,
    prefixes: &mut [f64],
    factors: &mut [f64],
) {
    let mut prefix = 1.0;
    for ((p, factor), &message) in prefixes.iter_mut().zip(&mut *factors).zip(incoming) {
        *factor = (0.5 * message).clamp(-TANH_CAP, TANH_CAP).tanh();
        *p = prefix;
        prefix *= *factor;
    }
    let mut suffix = 1.0;
    for ((output, &p), &factor) in outgoing
        .iter_mut()
        .zip(prefixes.iter())
        .zip(factors.iter())
        .rev()
    {
        *output = 2.0 * (sign * p * suffix).clamp(-PRODUCT_CAP, PRODUCT_CAP).atanh();
        suffix *= factor;
    }
}

impl Graph<'_> {
    fn check_messages(&self, syndrome: &[u8], messages: &mut Messages) {
        for (range, &bit) in self.offsets.windows(2).zip(syndrome) {
            let (start, end) = (range[0], range[1]);
            let outgoing = &mut messages.outgoing[start..end];
            let sign = if bit == 0 { 1.0 } else { -1.0 };
            let degree = end - start;
            match degree {
                0 => {}
                1 => {
                    outgoing[0] = sign
                        * if self.sum_product {
                            2.0 * TANH_CAP
                        } else {
                            self.scale * MESSAGE_CAP
                        }
                }
                _ if self.sum_product => sum_product(
                    &messages.incoming[start..end],
                    outgoing,
                    sign,
                    &mut messages.prefixes[..degree],
                    &mut messages.factors[..degree],
                ),
                _ => min_sum(&messages.incoming[start..end], outgoing, sign, self.scale),
            }
        }
    }

    fn satisfies(&self, hard: &[u8], syndrome: &[u8]) -> bool {
        self.offsets.windows(2).zip(syndrome).all(|(range, &bit)| {
            self.variables[range[0]..range[1]]
                .iter()
                .fold(0, |parity, &column| parity ^ hard[column])
                == bit
        })
    }

    fn decode_leg(
        &self,
        syndrome: &[u8],
        messages: &mut Messages,
        hard: &mut [u8],
        posterior: &mut [f64],
        strengths: Option<&[f64]>,
        iterations: usize,
    ) -> Result<(usize, bool), i32> {
        for (message, &column) in messages.incoming.iter_mut().zip(self.variables) {
            *message = self.prior[column];
        }
        for iteration in 1..=iterations {
            self.check_messages(syndrome, messages);
            if let Some(gamma) = strengths {
                // Eq. (4): update the channel bias from the previous marginal.
                for ((value, &prior), &strength) in posterior.iter_mut().zip(self.prior).zip(gamma)
                {
                    *value = prior + strength * (*value - prior);
                }
            } else {
                posterior.fill(0.0);
            }
            for (&column, &message) in self.variables.iter().zip(&messages.outgoing) {
                posterior[column] += message;
            }
            for ((value, &prior), bit) in posterior.iter_mut().zip(self.prior).zip(hard.iter_mut())
            {
                if strengths.is_none() {
                    *value += prior;
                }
                if !value.is_finite() {
                    return Err(3);
                }
                *bit = u8::from(*value < 0.0);
            }
            if self.satisfies(hard, syndrome) {
                return Ok((iteration, true));
            }
            for ((message, &outgoing), &column) in messages
                .incoming
                .iter_mut()
                .zip(&messages.outgoing)
                .zip(self.variables)
            {
                *message = (posterior[column] - outgoing).clamp(-MESSAGE_CAP, MESSAGE_CAP);
            }
        }
        Ok((iterations, false))
    }

    fn decode(
        &self,
        syndrome: &[u8],
        messages: &mut Messages,
        hard: &mut [u8],
        posterior: &mut [f64],
    ) -> Result<(usize, bool), i32> {
        posterior.copy_from_slice(self.prior);
        if self.variables.is_empty() {
            for (&value, bit) in posterior.iter().zip(hard.iter_mut()) {
                *bit = u8::from(value < 0.0);
            }
            return Ok((0, self.satisfies(hard, syndrome)));
        }
        let Some(relay) = &self.relay else {
            return self.decode_leg(syndrome, messages, hard, posterior, None, self.iterations);
        };
        let mut best_cost = f64::INFINITY;
        let (mut count, mut found) = (0, 0);
        for (gamma, &limit) in relay
            .strengths
            .chunks_exact(self.prior.len())
            .zip(relay.iterations)
        {
            // Reset edge messages but pass the result marginals to the next leg.
            let (steps, done) =
                self.decode_leg(syndrome, messages, hard, posterior, Some(gamma), limit)?;
            count += steps;
            if done {
                let cost: f64 = hard
                    .iter()
                    .zip(self.prior)
                    .filter_map(|(&bit, &prior)| (bit != 0).then_some(prior))
                    .sum();
                if found == 0 || cost < best_cost {
                    best_cost = cost;
                    messages.best_hard.copy_from_slice(hard);
                    messages.best_post.copy_from_slice(posterior);
                }
                found += 1;
                if found >= relay.solutions {
                    break;
                }
            }
        }
        if found > 0 {
            hard.copy_from_slice(&messages.best_hard);
            posterior.copy_from_slice(&messages.best_post);
        }
        Ok((count, found > 0))
    }

    fn run(&self, syndromes: &[u8], outputs: Rows) -> Result<(), i32> {
        let edges = self.variables.len();
        let width = if self.sum_product { self.max_degree } else { 0 };
        // Native callers must receive a resource status rather than aborting
        // the process when allocating an arbitrary Tanner graph workspace.
        fn zeroed(len: usize) -> Result<Vec<f64>, i32> {
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(|_| 2)?;
            data.resize(len, 0.0);
            Ok(data)
        }
        let best_len = if self.relay.is_some() {
            self.prior.len()
        } else {
            0
        };
        let mut best_hard = Vec::new();
        best_hard.try_reserve_exact(best_len).map_err(|_| 2)?;
        best_hard.resize(best_len, 0);
        let mut messages = Messages {
            incoming: zeroed(edges)?,
            outgoing: zeroed(edges)?,
            prefixes: zeroed(width)?,
            factors: zeroed(width)?,
            best_hard,
            best_post: zeroed(best_len)?,
        };
        for (((syndrome, hard), posterior), (iterations, converged)) in syndromes
            .chunks_exact(self.offsets.len() - 1)
            .zip(outputs.hard.chunks_exact_mut(self.prior.len()))
            .zip(outputs.posterior.chunks_exact_mut(self.prior.len()))
            .zip(outputs.iterations.iter_mut().zip(outputs.converged))
        {
            let (count, done) = self.decode(syndrome, &mut messages, hard, posterior)?;
            *iterations = count;
            *converged = u8::from(done);
        }
        Ok(())
    }
}

struct Rows<'a> {
    hard: &'a mut [u8],
    posterior: &'a mut [f64],
    iterations: &'a mut [usize],
    converged: &'a mut [u8],
}

unsafe fn decode(input: &Input, output: &Output, relay: Option<&RelayInput>) -> Result<(), i32> {
    if input.checks == 0
        || input.bits == 0
        || input.shots == 0
        || input.iterations == 0
        || !input.scale.is_finite()
        || !(0.0 < input.scale && input.scale <= 1.0)
        || input.sum_product > 1
    {
        return Err(1);
    }
    let size = input.shots.checked_mul(input.bits).ok_or(1)?;
    let (offsets, variables, syndromes, prior, rows) = unsafe {
        (
            buffer(input.check_offsets, input.checks.checked_add(1).ok_or(1)?).ok_or(1)?,
            buffer(input.variables, input.edges).ok_or(1)?,
            buffer(
                input.syndromes,
                input.shots.checked_mul(input.checks).ok_or(1)?,
            )
            .ok_or(1)?,
            buffer(input.prior, input.bits).ok_or(1)?,
            Rows {
                hard: buffer_mut(output.hard, size).ok_or(1)?,
                posterior: buffer_mut(output.posterior, size).ok_or(1)?,
                iterations: buffer_mut(output.iterations, input.shots).ok_or(1)?,
                converged: buffer_mut(output.converged, input.shots).ok_or(1)?,
            },
        )
    };
    if offsets[0] != 0
        || offsets.last() != Some(&input.edges)
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
        || syndromes.iter().any(|&bit| bit > 1)
        || variables.iter().any(|&q| q >= input.bits)
        || prior.iter().any(|value| !value.is_finite())
    {
        return Err(1);
    }
    let max_degree = offsets
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .max()
        .unwrap_or(0);
    let relay = if let Some(config) = relay {
        if config.legs == 0 || config.solutions == 0 || config.solutions > config.legs {
            return Err(1);
        }
        let strengths = unsafe {
            buffer(
                config.strengths,
                config.legs.checked_mul(input.bits).ok_or(1)?,
            )
            .ok_or(1)?
        };
        let iterations = unsafe { buffer(config.iterations, config.legs).ok_or(1)? };
        if strengths.iter().any(|v| !v.is_finite())
            || iterations.contains(&0)
            || iterations
                .iter()
                .try_fold(0usize, |acc, &v| acc.checked_add(v))
                .is_none()
        {
            return Err(1);
        }
        Some(Relay {
            strengths,
            iterations,
            solutions: config.solutions,
        })
    } else {
        None
    };
    let graph = Graph {
        offsets,
        variables,
        prior,
        max_degree,
        iterations: input.iterations,
        scale: input.scale,
        sum_product: input.sum_product == 1,
        relay,
    };
    let available = thread::available_parallelism().map_or(1, usize::from);
    let requested = if input.workers == 0 {
        available
    } else {
        input.workers.min(available)
    };
    let min_rows = 8192_usize.div_ceil(input.edges.max(input.bits)).max(2);
    let workers = requested.min(input.shots.div_ceil(min_rows));
    if workers <= 1 {
        return graph.run(syndromes, rows);
    }
    let chunk = input.shots.div_ceil(workers);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        handles.try_reserve_exact(workers).map_err(|_| 2)?;
        let chunks = rows
            .hard
            .chunks_mut(chunk * input.bits)
            .zip(rows.posterior.chunks_mut(chunk * input.bits))
            .zip(
                rows.iterations
                    .chunks_mut(chunk)
                    .zip(rows.converged.chunks_mut(chunk)),
            );
        for (syndromes, ((hard, posterior), (iterations, converged))) in
            syndromes.chunks(chunk * input.checks).zip(chunks)
        {
            let graph = &graph;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        graph.run(
                            syndromes,
                            Rows {
                                hard,
                                posterior,
                                iterations,
                                converged,
                            },
                        )
                    })
                    .map_err(|_| 2)?,
            );
        }
        for handle in handles {
            handle.join().map_err(|_| 2)??;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_qldpc_bp(input: *const Input, output: *const Output) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null() || !input.is_aligned() || output.is_null() || !output.is_aligned() {
            return 1;
        }
        match unsafe { decode(&*input, &*output, None) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_qldpc_relay(
    input: *const Input,
    output: *const Output,
    relay: *const RelayInput,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        if input.is_null()
            || !input.is_aligned()
            || output.is_null()
            || !output.is_aligned()
            || relay.is_null()
            || !relay.is_aligned()
        {
            return 1;
        }
        match unsafe { decode(&*input, &*output, Some(&*relay)) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}

// Serial order-zero localized statistics decoding. Each cluster owns a
// disjoint set of detector rows; its local column-echelon basis carries a
// witness in fault coordinates, without materializing a dense augmented matrix.
type Indices = Vec<usize>;
type BasisEntry = (Indices, Indices);

#[derive(Default)]
struct LsdCluster {
    checks: Indices,
    residual: Indices,
    frontier: BinaryHeap<Reverse<(usize, usize)>>,
}

// Columns and witnesses are sorted unique index vectors. Symmetric difference
// is a streaming merge, avoiding node allocations and pointer chasing.
fn xor_sets(a: &[usize], b: &[usize]) -> Result<Indices, i32> {
    let mut out = reserved(a.len().saturating_add(b.len())).ok_or(2)?;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    Ok(out)
}

impl LsdCluster {
    fn solve(&self, basis: &[Option<BasisEntry>]) -> Result<Option<Indices>, i32> {
        let mut residual = self.residual.clone();
        let mut faults = Indices::new();
        while let Some(&pivot) = residual.last() {
            let Some((column, witness)) = &basis[pivot] else {
                return Ok(None);
            };
            residual = xor_sets(&residual, column)?;
            faults = xor_sets(&faults, witness)?;
        }
        Ok(Some(faults))
    }
}

fn copy_indices(indices: &[usize]) -> Result<Indices, i32> {
    let mut out = reserved(indices.len()).ok_or(2)?;
    out.extend_from_slice(indices);
    Ok(out)
}

struct LsdRefinement<'a> {
    costs: &'a [f64],
    order: usize,
    // None is unrestricted; Some(0) means exhausted.
    trials: Option<usize>,
}

impl LsdRefinement<'_> {
    fn refine(
        &mut self,
        cluster: &LsdCluster,
        solution: Indices,
        basis: &[Option<BasisEntry>],
        graph: &LsdGraph<'_>,
        owner: &[usize],
        root: usize,
        budget: usize,
    ) -> Result<Indices, i32> {
        let incident = cluster.checks.iter().fold(0usize, |count, &row| {
            count.saturating_add(graph.offsets[row + 1] - graph.offsets[row])
        });
        let mut candidates = reserved(incident).ok_or(2)?;
        for &row in &cluster.checks {
            candidates
                .extend_from_slice(&graph.variables[graph.offsets[row]..graph.offsets[row + 1]]);
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.sort_unstable_by_key(|&f| graph.rank[f]);

        let mut nulls = Vec::<Indices>::new();
        let mut retained = 0usize;
        for &fault in &candidates {
            if graph.by_fault[fault].iter().any(|&row| owner[row] != root) {
                continue;
            }
            let mut column = copy_indices(&graph.by_fault[fault])?;
            let mut witness = copy_indices(&[fault])?;
            while let Some(&pivot) = column.last() {
                let Some((existing, combination)) = &basis[pivot] else {
                    break;
                };
                column = xor_sets(&column, existing)?;
                witness = xor_sets(&witness, combination)?;
            }
            if column.is_empty() && !witness.is_empty() {
                retained = retained
                    .saturating_add(witness.capacity())
                    .saturating_add(1);
                if retained
                    .saturating_add(candidates.len().saturating_mul(6))
                    .saturating_mul(256)
                    > budget
                {
                    return Err(2);
                }
                nulls.try_reserve(1).map_err(|_| 2)?;
                nulls.push(witness);
            }
        }

        let costs = self.costs;
        let cost = |faults: &[usize]| faults.iter().map(|&f| costs[f]).sum::<f64>();
        let mut best = copy_indices(&solution)?;
        let mut best_cost = cost(&best);
        // Lexicographic combination iteration uses O(order) stack-free
        // storage. Every candidate is relative to the order-zero solution.
        let n = nulls.len();
        for k in 1..=self.order.min(n) {
            let mut indices = reserved(k).ok_or(2)?;
            indices.extend(0..k);
            loop {
                if let Some(remaining) = &mut self.trials {
                    if *remaining == 0 {
                        return Err(3);
                    }
                    *remaining -= 1;
                }
                let mut candidate = copy_indices(&solution)?;
                for &i in &indices {
                    candidate = xor_sets(&candidate, &nulls[i])?;
                }
                let candidate_cost = cost(&candidate);
                if candidate_cost < best_cost {
                    best = candidate;
                    best_cost = candidate_cost;
                }
                let Some(pos) = (0..k).rev().find(|&i| indices[i] < n - k + i) else {
                    break;
                };
                indices[pos] += 1;
                for i in pos + 1..k {
                    indices[i] = indices[i - 1] + 1;
                }
            }
        }
        Ok(best)
    }
}

struct LsdGraph<'a> {
    offsets: &'a [usize],
    variables: &'a [usize],
    rank: &'a [usize],
    by_fault: &'a [Indices],
}

fn lsd_zero(
    offsets: &[usize],
    variables: &[usize],
    residual: &[u8],
    order: &[usize],
    budget: usize,
    correction: &mut [u8],
) -> Result<(), i32> {
    lsd_decode(
        offsets, variables, residual, order, budget, correction, None,
    )
}

fn lsd_base(checks: usize, bits: usize, edges: usize) -> usize {
    checks
        .saturating_add(bits)
        .saturating_add(1)
        .saturating_mul(512)
        .saturating_add(edges.saturating_mul(128))
}

fn lsd_columns(
    offsets: &[usize],
    variables: &[usize],
    checks: usize,
    bits: usize,
    budget: usize,
) -> Result<Vec<Indices>, i32> {
    if offsets.len() != checks.saturating_add(1)
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&variables.len())
        || offsets.windows(2).any(|p| p[0] > p[1])
        || variables.iter().any(|&v| v >= bits)
    {
        return Err(1);
    }
    if lsd_base(checks, bits, variables.len()) > budget {
        return Err(2);
    }
    let mut by_fault = filled(bits, Indices::new()).ok_or(2)?;
    for row in 0..checks {
        for &f in &variables[offsets[row]..offsets[row + 1]] {
            if by_fault[f].last() == Some(&row) {
                return Err(1);
            }
            by_fault[f].try_reserve(1).map_err(|_| 2)?;
            by_fault[f].push(row);
        }
    }
    Ok(by_fault)
}

fn lsd_decode(
    offsets: &[usize],
    variables: &[usize],
    residual: &[u8],
    order: &[usize],
    budget: usize,
    correction: &mut [u8],
    refinement: Option<LsdRefinement<'_>>,
) -> Result<(), i32> {
    let by_fault = lsd_columns(offsets, variables, residual.len(), order.len(), budget)?;
    lsd_decode_shared(
        offsets, variables, &by_fault, residual, order, budget, correction, refinement,
    )
}

fn lsd_decode_shared(
    offsets: &[usize],
    variables: &[usize],
    by_fault: &[Indices],
    residual: &[u8],
    order: &[usize],
    budget: usize,
    correction: &mut [u8],
    mut refinement: Option<LsdRefinement<'_>>,
) -> Result<(), i32> {
    let (m, n) = (residual.len(), order.len());
    if correction.len() != n || residual.iter().any(|&s| s > 1) {
        return Err(1);
    }
    if let Some(refine) = &refinement {
        if refine.costs.len() != n
            || refine.costs.iter().any(|&c| !c.is_finite() || c < 0.0)
            || !refine.costs.iter().sum::<f64>().is_finite()
        {
            return Err(1);
        }
    }
    let base = lsd_base(m, n, variables.len());
    if base > budget {
        return Err(2);
    }
    let missing = usize::MAX;
    let mut rank = filled(n, missing).ok_or(2)?;
    for (r, &f) in order.iter().enumerate() {
        if f >= n || rank[f] != missing {
            return Err(1);
        }
        rank[f] = r;
    }
    let mut clusters: Vec<Option<LsdCluster>> = reserved(m).ok_or(2)?;
    clusters.resize_with(m, || None);
    // Every pivot row is owned by exactly one cluster. A shared, direct
    // row-indexed basis remains valid when disjoint clusters are merged.
    let mut basis: Vec<Option<BasisEntry>> = reserved(m).ok_or(2)?;
    basis.resize_with(m, || None);
    let mut owner = filled(m, missing).ok_or(2)?;
    let mut selected = filled(n, false).ok_or(2)?;
    for row in 0..m {
        if residual[row] == 0 {
            continue;
        }
        owner[row] = row;
        let mut cluster = LsdCluster::default();
        cluster.checks.try_reserve(1).map_err(|_| 2)?;
        cluster.residual.try_reserve(1).map_err(|_| 2)?;
        cluster
            .frontier
            .try_reserve(offsets[row + 1] - offsets[row])
            .map_err(|_| 2)?;
        cluster.checks.push(row);
        cluster.residual.push(row);
        cluster.frontier.extend(
            variables[offsets[row]..offsets[row + 1]]
                .iter()
                .map(|&f| Reverse((rank[f], f))),
        );
        clusters[row] = Some(cluster);
    }
    let mut fill = 0usize;
    for root in 0..m {
        let Some(mut cluster) = clusters[root].take() else {
            continue;
        };
        while cluster.solve(&basis)?.is_none() {
            let Some(Reverse((_, fault))) = cluster.frontier.pop() else {
                break;
            };
            if selected[fault] {
                continue;
            }
            selected[fault] = true;
            let mut column = copy_indices(&by_fault[fault])?;
            for &row in &by_fault[fault] {
                let other = owner[row];
                if other == root {
                    continue;
                }
                if other == missing {
                    owner[row] = root;
                    cluster.checks.try_reserve(1).map_err(|_| 2)?;
                    cluster
                        .frontier
                        .try_reserve(offsets[row + 1] - offsets[row])
                        .map_err(|_| 2)?;
                    cluster.checks.push(row);
                    cluster.frontier.extend(
                        variables[offsets[row]..offsets[row + 1]]
                            .iter()
                            .filter(|&&f| !selected[f])
                            .map(|&f| Reverse((rank[f], f))),
                    );
                } else {
                    let Some(mut merged) = clusters[other].take() else {
                        return Err(1);
                    };
                    for &r in &merged.checks {
                        owner[r] = root;
                    }
                    cluster
                        .checks
                        .try_reserve(merged.checks.len())
                        .map_err(|_| 2)?;
                    cluster
                        .frontier
                        .try_reserve(merged.frontier.len())
                        .map_err(|_| 2)?;
                    cluster.checks.append(&mut merged.checks);
                    cluster.residual = xor_sets(&cluster.residual, &merged.residual)?;
                    cluster.frontier.append(&mut merged.frontier);
                }
            }
            let mut witness = copy_indices(&[fault])?;
            while let Some(&pivot) = column.last() {
                if let Some((existing, combination)) = &basis[pivot] {
                    column = xor_sets(&column, existing)?;
                    witness = xor_sets(&witness, combination)?;
                } else {
                    fill = fill
                        .saturating_add(column.capacity())
                        .saturating_add(witness.capacity());
                    if base.saturating_add(fill.saturating_mul(256)) > budget {
                        return Err(2);
                    }
                    basis[pivot] = Some((column, witness));
                    break;
                }
            }
        }
        clusters[root] = Some(cluster);
    }
    correction.fill(0);
    let graph = LsdGraph {
        offsets,
        variables,
        rank: &rank,
        by_fault,
    };
    for (root, cluster) in clusters.iter().enumerate() {
        let Some(cluster) = cluster else {
            continue;
        };
        if let Some(mut solution) = cluster.solve(&basis)? {
            if let Some(refine) = &mut refinement {
                if refine.order > 0 {
                    solution = refine.refine(
                        cluster,
                        solution,
                        &basis,
                        &graph,
                        &owner,
                        root,
                        budget.saturating_sub(base.saturating_add(fill.saturating_mul(256))),
                    )?;
                }
            }
            for fault in solution {
                correction[fault] = 1;
            }
        }
    }
    Ok(())
}

#[repr(C)]
pub struct LsdInput {
    offsets: *const usize,
    variables: *const usize,
    residual: *const u8,
    order: *const usize,
    checks: usize,
    edges: usize,
    bits: usize,
    budget: usize,
}

unsafe fn lsd_entry(
    input: *const LsdInput,
    correction: *mut u8,
    refine: Option<(*const f64, usize, usize)>,
) -> i32 {
    let Some(input) = (unsafe { buffer(input, 1) }).and_then(|a| a.first()) else {
        return 1;
    };
    let Some(n_offsets) = input.checks.checked_add(1) else {
        return 1;
    };
    let Some(offsets) = (unsafe { buffer(input.offsets, n_offsets) }) else {
        return 1;
    };
    let Some(variables) = (unsafe { buffer(input.variables, input.edges) }) else {
        return 1;
    };
    let Some(residual) = (unsafe { buffer(input.residual, input.checks) }) else {
        return 1;
    };
    let Some(order) = (unsafe { buffer(input.order, input.bits) }) else {
        return 1;
    };
    let Some(correction) = (unsafe { buffer_mut(correction, input.bits) }) else {
        return 1;
    };
    let result = if let Some((costs, order_limit, max_trials)) = refine {
        let Some(costs) = (unsafe { buffer(costs, input.bits) }) else {
            return 1;
        };
        lsd_decode(
            offsets,
            variables,
            residual,
            order,
            input.budget,
            correction,
            Some(LsdRefinement {
                costs,
                order: order_limit,
                trials: if max_trials == 0 {
                    None
                } else {
                    Some(max_trials)
                },
            }),
        )
    } else {
        lsd_zero(
            offsets,
            variables,
            residual,
            order,
            input.budget,
            correction,
        )
    };
    match result {
        Ok(()) => 0,
        Err(status) => status,
    }
}

#[no_mangle]
pub unsafe extern "C" fn openqml_qldpc_lsd(input: *const LsdInput, correction: *mut u8) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || unsafe { lsd_entry(input, correction, None) })
}

#[no_mangle]
pub unsafe extern "C" fn openqml_qldpc_lsd_refine(
    input: *const LsdInput,
    costs: *const f64,
    order: usize,
    max_trials: usize,
    correction: *mut u8,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || unsafe {
        lsd_entry(input, correction, Some((costs, order, max_trials)))
    })
}

#[repr(C)]
pub struct LsdBatchInput {
    offsets: *const usize,
    variables: *const usize,
    residuals: *const u8,
    orders: *const usize,
    costs: *const f64,
    checks: usize,
    edges: usize,
    bits: usize,
    shots: usize,
    budget: usize,
    workers: usize,
    refine_order: usize,
    max_trials: usize,
}

struct LsdBatchGraph<'a> {
    offsets: &'a [usize],
    variables: &'a [usize],
    by_fault: &'a [Indices],
    costs: Option<&'a [f64]>,
    order: usize,
    trials: Option<usize>,
    checks: usize,
    bits: usize,
}

impl LsdBatchGraph<'_> {
    fn run(
        &self,
        residuals: &[u8],
        orders: &[usize],
        correction: &mut [u8],
        budget: usize,
    ) -> Result<(), i32> {
        for ((residual, order), out) in residuals
            .chunks_exact(self.checks)
            .zip(orders.chunks_exact(self.bits))
            .zip(correction.chunks_exact_mut(self.bits))
        {
            // Trial limits apply independently to each syndrome, not each
            // thread or cluster. Correlated faults within a shot are unchanged.
            let refinement = self.costs.map(|costs| LsdRefinement {
                costs,
                order: self.order,
                trials: self.trials,
            });
            lsd_decode_shared(
                self.offsets,
                self.variables,
                self.by_fault,
                residual,
                order,
                budget,
                out,
                refinement,
            )?;
        }
        Ok(())
    }
}

unsafe fn lsd_batch_entry(input: *const LsdBatchInput, correction: *mut u8) -> Result<(), i32> {
    let input = unsafe { buffer(input, 1) }
        .and_then(|a| a.first())
        .ok_or(1)?;
    if input.checks == 0 || input.bits == 0 || input.shots == 0 {
        return Err(1);
    }
    let size = input.shots.checked_mul(input.bits).ok_or(1)?;
    let (offsets, variables, residuals, orders, correction) = unsafe {
        (
            buffer(input.offsets, input.checks.checked_add(1).ok_or(1)?).ok_or(1)?,
            buffer(input.variables, input.edges).ok_or(1)?,
            buffer(
                input.residuals,
                input.shots.checked_mul(input.checks).ok_or(1)?,
            )
            .ok_or(1)?,
            buffer(input.orders, size).ok_or(1)?,
            buffer_mut(correction, size).ok_or(1)?,
        )
    };
    let costs = if input.refine_order == 0 {
        None
    } else {
        Some(unsafe { buffer(input.costs, input.bits) }.ok_or(1)?)
    };
    let by_fault = lsd_columns(offsets, variables, input.checks, input.bits, input.budget)?;
    let graph = LsdBatchGraph {
        offsets,
        variables,
        by_fault: &by_fault,
        costs,
        order: input.refine_order,
        trials: (input.max_trials != 0).then_some(input.max_trials),
        checks: input.checks,
        bits: input.bits,
    };
    let base = lsd_base(input.checks, input.bits, input.edges);
    let available = thread::available_parallelism().map_or(1, usize::from);
    let requested = if input.workers == 0 {
        let min_rows = 4096_usize.div_ceil(input.edges.max(input.bits)).max(1);
        available.min(input.shots.div_ceil(min_rows))
    } else {
        input.workers.min(available)
    };
    let mut workers = requested.min(input.shots).min(input.budget / base);
    // Conservative independent workspace budgets. If a difficult syndrome
    // exceeds its share, retry with lower concurrency rather than rejecting a
    // batch that fits serial execution. All partially written rows are rerun.
    while workers > 1 {
        let chunk = input.shots.div_ceil(workers);
        let per_worker = input.budget / workers;
        let result = thread::scope(|scope| {
            let mut handles = reserved(workers).ok_or(2)?;
            for ((residual, order), out) in residuals
                .chunks(chunk * input.checks)
                .zip(orders.chunks(chunk * input.bits))
                .zip(correction.chunks_mut(chunk * input.bits))
            {
                let graph = &graph;
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || graph.run(residual, order, out, per_worker))
                        .map_err(|_| 2)?,
                );
            }
            let mut status = Ok(());
            for handle in handles {
                if let Err(code) = handle.join().map_err(|_| i32::MIN)? {
                    if status.is_ok() || code != 2 {
                        status = Err(code);
                    }
                }
            }
            status
        });
        match result {
            Ok(()) => return Ok(()),
            Err(2) => workers /= 2,
            Err(code) => return Err(code),
        }
    }
    graph.run(residuals, orders, correction, input.budget)
}

#[no_mangle]
pub unsafe extern "C" fn openqml_qldpc_lsd_batch(
    input: *const LsdBatchInput,
    correction: *mut u8,
) -> i32 {
    crate::ffi::catch_panic(i32::MIN, || {
        match unsafe { lsd_batch_entry(input, correction) } {
            Ok(()) => 0,
            Err(status) => status,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localized_elimination_merges_checks_and_returns_a_syndrome_witness() {
        let mut out = [0u8; 4];
        let offsets = [0, 2, 4, 5, 5];
        let variables = [0, 1, 0, 2, 3];
        let order = [0, 3, 1, 2];
        lsd_zero(
            &offsets,
            &variables,
            &[1, 1, 1, 0],
            &order,
            100_000,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [1, 0, 0, 1]);
        assert_eq!(
            lsd_zero(&offsets, &variables, &[1, 1, 1, 0], &order, 1, &mut out),
            Err(2)
        );
    }

    #[test]
    fn localized_null_space_search_reduces_channel_cost() {
        let offsets = [0, 6, 9, 12, 17];
        let variables = [0, 1, 2, 4, 5, 6, 1, 3, 6, 1, 3, 4, 0, 2, 3, 4, 6];
        let residual = [1, 0, 1, 0];
        let order = [5, 1, 3, 6, 4, 0, 2];
        let costs = [15.0, 10.0, 2.0, 18.0, 9.0, 6.0, 19.0];
        let mut out = [0; 7];
        for (k, expected) in [37.0, 31.0, 17.0].into_iter().enumerate() {
            lsd_decode(
                &offsets,
                &variables,
                &residual,
                &order,
                1_000_000,
                &mut out,
                Some(LsdRefinement {
                    costs: &costs,
                    order: k,
                    trials: None,
                }),
            )
            .unwrap();
            let cost = out
                .iter()
                .zip(costs)
                .map(|(&bit, cost)| f64::from(bit) * cost)
                .sum::<f64>();
            assert_eq!(cost, expected);
            for (row, pair) in offsets.windows(2).enumerate() {
                let syndrome = variables[pair[0]..pair[1]]
                    .iter()
                    .fold(0, |value, &fault| value ^ out[fault]);
                assert_eq!(syndrome, residual[row]);
            }
        }
        assert_eq!(
            lsd_decode(
                &offsets,
                &variables,
                &residual,
                &order,
                1_000_000,
                &mut out,
                Some(LsdRefinement {
                    costs: &costs,
                    order: 2,
                    trials: Some(1),
                }),
            ),
            Err(3)
        );
    }

    #[test]
    fn relay_keeps_lowest_cost_valid_candidate() {
        let graph = Graph {
            offsets: &[0, 2],
            variables: &[0, 1],
            prior: &[2.0, 1.0],
            max_degree: 2,
            iterations: 1,
            scale: 1.0,
            sum_product: false,
            relay: Some(Relay {
                strengths: &[0.0, 0.0, -0.5, 0.25],
                iterations: &[1, 1],
                solutions: 2,
            }),
        };
        let mut hard = [0; 2];
        let mut posterior = [0.0; 2];
        let mut iterations = [0];
        let mut converged = [0];
        graph
            .run(
                &[1],
                Rows {
                    hard: &mut hard,
                    posterior: &mut posterior,
                    iterations: &mut iterations,
                    converged: &mut converged,
                },
            )
            .unwrap();
        assert_eq!(hard, [0, 1]);
        assert_eq!(posterior, [1.0, -1.0]);
        assert_eq!(iterations, [2]);
        assert_eq!(converged, [1]);
    }
}
