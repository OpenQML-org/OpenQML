"""Shared exact Pauli readouts without retained states or full-state constants."""

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir.observables import PauliString, SparsePauliString, _masks, _pauli_terms


def _diagonal_value(diagonal, mask, num_qubits):
    """Marginalize unused wires before contracting the requested Z parity."""
    shape = diagonal.shape[:-1]
    axes = tuple(
        len(shape) + q for q in range(num_qubits) if not mask & (1 << (num_qubits - q - 1))
    )
    value = diagonal.reshape(shape + (2,) * num_qubits)
    if axes:
        value = value.sum(axis=axes)
    for _ in range(num_qubits - len(axes)):
        value = value[..., 0] - value[..., 1]
    return value


def _walsh(diagonal, num_qubits, ops):
    """Unnormalized Walsh coefficients in computational-basis bit order."""
    shape, value = diagonal.shape, diagonal
    for bit in range(num_qubits):
        stride = 1 << bit
        block = value.reshape(shape[:-1] + (shape[-1] // (2 * stride), 2, stride))
        left, right = block[..., 0, :], block[..., 1, :]
        pair = (left + right, left - right)
        value = (
            ops.xp.stack(pair, dim=-2) if ops.backend == "torch" else ops.xp.stack(pair, axis=-2)
        ).reshape(shape)
    return value


def _sparse_walsh(diagonal, masks, num_qubits, values):
    """Evaluate just the requested coefficients, sharing their intermediate marginals."""
    if len(masks) == 1:
        word, mask = masks[0]
        values[word] = _diagonal_value(diagonal, mask, num_qubits)
        return
    active_width = max(mask for _, mask in masks).bit_length()
    if active_width < num_qubits:
        shape = diagonal.shape[:-1] + (1 << (num_qubits - active_width), 1 << active_width)
        diagonal = diagonal.reshape(shape).sum(axis=-2)
    half = 1 << (active_width - 1)
    sums, differences = [], []
    for word, mask in masks:
        if mask & half:
            differences.append((word, mask ^ half))
        else:
            sums.append((word, mask))
    low, high = diagonal[..., :half], diagonal[..., half:]
    if sums:
        _sparse_walsh(low + high, sums, active_width - 1, values)
    if differences:
        _sparse_walsh(low - high, differences, active_width - 1, values)


def _pauli_flip_groups(words):
    groups = {}
    for word in words:
        flip, _ = _masks(word[::-1])
        groups.setdefault(flip, []).append(word)
    return tuple(
        tuple(group[start : start + 8])
        for flip, group in groups.items()
        if flip or len(group) <= 8
        for start in range(0, len(group) - 1, 8)
    )


def _grouped_pauli_readouts(state, words):
    from ._device_ops import device_pauli_expectations

    groups = get_compute_kernel().plan(
        "pauli-flip-groups", words, lambda: _pauli_flip_groups(words)
    )
    values = {}
    for group in groups:
        try:
            outputs = device_pauli_expectations(state, group)
        except ResourceError:
            continue
        values.update((word, outputs[..., i]) for i, word in enumerate(group))
    return values


def _evaluate_readouts(observables, num_qubits, ops, anchor, diagonal, pauli, *, grouped=None):
    """Share unit-coefficient terms, retaining sparse output routes and order.

    Dense diagonal queries use a full Walsh transform. Sparse queries share
    partial reductions and marginalize unused wires. Validation includes zero
    terms; zero coefficients skip execution without changing their gradient.
    All runtime tensors belong to this invocation and remain in native autodiff.
    """
    routes, words = [], {}
    for observable in observables:
        route = []
        for term in _pauli_terms(observable):
            if isinstance(term, PauliString) and len(term.paulis) == num_qubits:
                word = term.paulis
            elif isinstance(term, SparsePauliString) and term.num_qubits == num_qubits:
                labels = ["I"] * num_qubits
                for wire, label in term.sites:
                    labels[wire] = label
                word = "".join(labels)
            else:
                raise ValidationError("Observable width must equal the circuit's qubit count.")
            if term.coefficient:
                if word not in words:
                    words[word] = None
                route.append((word, term.coefficient))
        routes.append(route)
    if not routes:
        raise ValidationError("Expectation readouts require at least one observable.")
    if grouped is not None:
        words.update(grouped(tuple(words)))
    masks = {
        word: sum(1 << (num_qubits - q - 1) for q, p in enumerate(word) if p == "Z")
        for word in words
        if words[word] is None and "X" not in word and "Y" not in word
    }
    if masks:
        probabilities = diagonal()
        if len(masks) >= max(8, (1 << num_qubits) // 4):
            spectrum = _walsh(probabilities, num_qubits, ops)
            for word, mask in masks.items():
                words[word] = spectrum[..., mask]
        elif len(masks) >= 3:
            _sparse_walsh(probabilities, tuple(masks.items()), num_qubits, words)
        else:
            for word, mask in masks.items():
                words[word] = _diagonal_value(probabilities, mask, num_qubits)
    for word in words:
        if words[word] is None:
            words[word] = pauli(word)
    zero, values = ops.real(anchor) * 0, []
    for route in routes:
        if len(route) == 1:
            word, coefficient = route[0]
            values.append(words[word] if coefficient == 1 else coefficient * words[word])
            continue
        total = zero
        for word, coefficient in route:
            total = total + coefficient * words[word]
        values.append(total)
    return (
        ops.xp.stack(tuple(values), dim=-1)
        if ops.backend == "torch"
        else ops.xp.stack(tuple(values), axis=-1)
    )
