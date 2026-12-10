"""Exact Pauli contractions over one evolved open-boundary MPS."""

import numpy as np

from ..compute.kernel import get_compute_kernel

# (bra index, ket index, Pauli matrix element)
_ELEMENTS = {
    "I": ((0, 0, 1), (1, 1, 1)),
    "X": ((0, 1, 1), (1, 0, 1)),
    "Y": ((0, 1, -1j), (1, 0, 1j)),
    "Z": ((0, 0, 1), (1, 1, -1)),
    "0": ((0, 0, 1),),
    "1": ((1, 1, 1),),
}


def projector_word(terms):
    """Recognize a one-wire projector before subtracting Pauli expectations."""
    if len(terms) == 2:
        a, b = terms
        if a.paulis.count("I") != len(a.paulis):
            a, b = b, a
        if (
            a.coefficient == 0.5
            and a.paulis.count("I") == len(a.paulis)
            and abs(b.coefficient) == 0.5
            and b.paulis.count("I") == len(b.paulis) - 1
            and "Z" in b.paulis
        ):
            return b.paulis.replace("Z", "1" if b.coefficient < 0 else "0")
    return None


_PAULI_CODES = {"I": 0, "X": 1, "Y": 2, "Z": 3, "0": 4, "1": 5}


def _load_mps_transfer_c():
    try:
        from . import _cpu_kernels as _ck
    except ImportError:
        return None, None, None
    return (
        getattr(_ck, "mps_transfer_left", None),
        getattr(_ck, "mps_transfer_right", None),
        getattr(_ck, "mps_pauli_expectation_batch", None),
    )


_MPS_TRANSFER_C, _MPS_TRANSFER_RIGHT_C, _MPS_PAULI_BATCH_C = _load_mps_transfer_c()


def _right_id(env, site, kernel):
    if (
        _MPS_TRANSFER_RIGHT_C is not None
        and isinstance(env, np.ndarray)
        and isinstance(site, np.ndarray)
        and env.dtype == np.complex128
        and site.dtype == np.complex128
    ):
        env_c = np.ascontiguousarray(env, dtype=np.complex128)
        site_c = np.ascontiguousarray(site, dtype=np.complex128)
        out = np.empty((site_c.shape[0], site_c.shape[0]), dtype=np.complex128)
        _MPS_TRANSFER_RIGHT_C(env_c, site_c, 0, out, True)
        return out
    a, b = site[:, 0, :], site[:, 1, :]
    return kernel.matmul(kernel.matmul(a, env), a.conj().T) + kernel.matmul(
        kernel.matmul(b, env), b.conj().T
    )


def _left(env, site, pauli, kernel):
    if (
        _MPS_TRANSFER_C is not None
        and isinstance(env, np.ndarray)
        and isinstance(site, np.ndarray)
        and env.dtype == np.complex128
        and site.dtype == np.complex128
    ):
        env_c = np.ascontiguousarray(env, dtype=np.complex128)
        site_c = np.ascontiguousarray(site, dtype=np.complex128)
        out = np.empty((site_c.shape[2], site_c.shape[2]), dtype=np.complex128)
        _MPS_TRANSFER_C(env_c, site_c, _PAULI_CODES[pauli], out, True)
        return out
    result = np.zeros((site.shape[2], site.shape[2]), dtype=complex)
    for s, t, coefficient in _ELEMENTS[pauli]:
        product = kernel.matmul(env, site[:, t, :])
        result += coefficient * kernel.matmul(site[:, s, :].conj().T, product)
    return result


def read_words(sites, order, words, workspace):
    """Share exact identity environments; retain only right boundaries actually used."""
    width = len(sites)
    words_list = list(words)
    n_words = len(words_list)
    if n_words == 0:
        return {}, 0

    # Fast GIL-free OpenMP C99 batch path when all sites are complex128 ndarrays
    if _MPS_PAULI_BATCH_C is not None and all(
        isinstance(s, np.ndarray) and s.dtype == np.complex128 for s in sites
    ):
        codes = np.empty((n_words, width), dtype=np.int32)
        starts = np.empty(n_words, dtype=np.int32)
        stops = np.empty(n_words, dtype=np.int32)
        inner_steps = 0
        for idx, word in enumerate(words_list):
            first = -1
            last = -1
            for j, q in enumerate(order):
                code = _PAULI_CODES[word[q]]
                codes[idx, j] = code
                if code != 0:
                    if first < 0:
                        first = j
                    last = j
            if first < 0:
                starts[idx] = 0
                stops[idx] = 1
                inner_steps += 1
            else:
                starts[idx] = first
                stops[idx] = last + 1
                inner_steps += last + 1 - first
        sites_c = [np.ascontiguousarray(s, dtype=np.complex128) for s in sites]
        out = np.empty(n_words, dtype=np.float64)
        _MPS_PAULI_BATCH_C(sites_c, codes, starts, stops, out, True)
        max_start = int(np.max(starts))
        min_stop = int(np.min(stops))
        shared_steps = max_start + (width - min_stop) + inner_steps
        return {word: float(out[idx]) for idx, word in enumerate(words_list)}, shared_steps

    unit = np.ones((1, 1), dtype=complex)
    kernel = get_compute_kernel()
    values = {}
    straight = n_words * width
    groups, boundaries = {}, set()
    shared_steps = straight
    # The direct path retains one environment and no width-sized strings per term.
    if n_words > 1 and 512 * n_words <= workspace:
        inner = 0
        for word in words_list:
            first = next((i for i, q in enumerate(order) if word[q] != "I"), None)
            if first is None:
                first, stop = 0, 1
            else:
                stop = next(i + 1 for i in range(width - 1, first - 1, -1) if word[order[i]] != "I")
            groups.setdefault(first, []).append((word, stop))
            boundaries.add(stop)
            inner += stop - first
        shared_steps = max(groups) + width - min(boundaries) + inner
        storage = 512 * n_words + sum(16 * sites[b - 1].shape[2] ** 2 for b in boundaries)
        if storage > workspace:
            shared_steps = straight
    if shared_steps >= straight:
        for word in words_list:
            env = unit
            for site, wire in zip(sites, order, strict=True):
                env = _left(env, site, word[wire], kernel)
            values[word] = float(env[0, 0].real)
        return values, straight

    right, env = {width: unit}, unit
    for i in range(width - 1, min(boundaries) - 1, -1):
        env = _right_id(env, sites[i], kernel)
        if i in boundaries:
            right[i] = env
    left = unit
    last_start = max(groups)
    for i in range(last_start + 1):
        for word, stop in groups.get(i, ()):
            env = left
            for j in range(i, stop):
                env = _left(env, sites[j], word[order[j]], kernel)
            values[word] = float(np.sum(env * right[stop].T).real)
        if i < last_start:
            left = _left(left, sites[i], "I", kernel)
    return values, shared_steps
