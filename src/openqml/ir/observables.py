"""Real Pauli observables and sums; characters follow q0, q1, ... order."""

from dataclasses import dataclass
from numbers import Real

from ..errors import ValidationError
from .parameters import real


def _masks(paulis):
    """Encode X and Z supports with the first character at bit zero."""
    return (
        sum(1 << q for q, p in enumerate(paulis) if p in "XY"),
        sum(1 << q for q, p in enumerate(paulis) if p in "YZ"),
    )


def _site_masks(sites):
    """Pack a sparse Pauli site's register index directly as a bit position."""
    x, z = 0, 0
    for q, axis in sites:
        if axis in "XY":
            x |= 1 << q
        if axis in "YZ":
            z |= 1 << q
    return x, z


@dataclass(frozen=True)
class PauliString:
    paulis: str
    coefficient: float = 1.0

    def __post_init__(self):
        if not isinstance(self.paulis, str) or not self.paulis or set(self.paulis) - set("IXYZ"):
            raise ValidationError("A Pauli string is a nonempty string over I, X, Y, Z.")
        object.__setattr__(self, "coefficient", real(self.coefficient))

    def __neg__(self) -> "PauliString":
        return PauliString(self.paulis, -self.coefficient)

    def __mul__(self, other) -> "PauliString":
        if isinstance(other, bool) or not isinstance(other, Real):
            return NotImplemented
        return PauliString(self.paulis, self.coefficient * real(other))

    def __rmul__(self, other) -> "PauliString":
        return self.__mul__(other)

    def __add__(self, other) -> "Hamiltonian":
        if isinstance(other, PauliString):
            if len(self.paulis) != len(other.paulis):
                raise ValidationError(
                    f"Cannot add PauliString of width {len(self.paulis)} and {len(other.paulis)}."
                )
            return Hamiltonian((self, other))
        if isinstance(other, Hamiltonian):
            if len(self.paulis) != other.num_qubits:
                raise ValidationError(
                    f"Cannot add PauliString of width {len(self.paulis)} and "
                    f"Hamiltonian of width {other.num_qubits}."
                )
            return Hamiltonian((self,) + other.terms)
        return NotImplemented

    def __radd__(self, other) -> "Hamiltonian":
        return self.__add__(other)

    def __sub__(self, other) -> "Hamiltonian":
        if isinstance(other, (PauliString, Hamiltonian)):
            return self + (-other)
        return NotImplemented

    def __rsub__(self, other) -> "Hamiltonian":
        if isinstance(other, (PauliString, Hamiltonian)):
            return other + (-self)
        return NotImplemented


@dataclass(frozen=True)
class Hamiltonian:
    terms: tuple[PauliString, ...]

    def __post_init__(self):
        try:
            terms = tuple(self.terms)
        except TypeError as exc:
            raise ValidationError("A Hamiltonian needs an iterable of Pauli terms.") from exc
        object.__setattr__(self, "terms", terms)
        if (
            not self.terms
            or any(not isinstance(p, PauliString) for p in self.terms)
            or len({len(p.paulis) for p in self.terms}) != 1
        ):
            raise ValidationError("A Hamiltonian needs Pauli terms of the same width.")

    @property
    def num_qubits(self) -> int:
        return len(self.terms[0].paulis)

    def __neg__(self) -> "Hamiltonian":
        return Hamiltonian(tuple(-t for t in self.terms))

    def __mul__(self, other) -> "Hamiltonian":
        if isinstance(other, bool) or not isinstance(other, Real):
            return NotImplemented
        scale = real(other)
        return Hamiltonian(tuple(t * scale for t in self.terms))

    def __rmul__(self, other) -> "Hamiltonian":
        return self.__mul__(other)

    def __add__(self, other) -> "Hamiltonian":
        if isinstance(other, PauliString):
            if self.num_qubits != len(other.paulis):
                raise ValidationError(
                    f"Cannot add Hamiltonian of width {self.num_qubits} and "
                    f"PauliString of width {len(other.paulis)}."
                )
            return Hamiltonian(self.terms + (other,))
        if isinstance(other, Hamiltonian):
            if self.num_qubits != other.num_qubits:
                raise ValidationError(
                    f"Cannot add Hamiltonians of width {self.num_qubits} and {other.num_qubits}."
                )
            return Hamiltonian(self.terms + other.terms)
        return NotImplemented

    def __radd__(self, other) -> "Hamiltonian":
        return self.__add__(other)

    def __sub__(self, other) -> "Hamiltonian":
        if isinstance(other, (PauliString, Hamiltonian)):
            return self + (-other)
        return NotImplemented

    def __rsub__(self, other) -> "Hamiltonian":
        if isinstance(other, (PauliString, Hamiltonian)):
            return (-self) + other
        return NotImplemented


def _basis_projector(width, wire, bit):
    identity = "I" * width
    z = identity[:wire] + "Z" + identity[wire + 1 :]
    return Hamiltonian((PauliString(identity, 0.5), PauliString(z, -0.5 if bit else 0.5)))


@dataclass(frozen=True)
class SparsePauliString:
    """A declared width and nonidentity sites, without width-sized strings."""

    num_qubits: int
    sites: tuple
    coefficient: float = 1.0

    def __post_init__(self):
        from collections.abc import Mapping

        from .core import integer

        width = integer(self.num_qubits, "num_qubits", 1)
        raw = self.sites.items() if isinstance(self.sites, Mapping) else self.sites
        try:
            sites = tuple((integer(q, "observable qubit"), p) for q, p in raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError("Sparse Pauli sites require (qubit, Pauli) pairs.") from exc
        if len({q for q, _ in sites}) != len(sites) or any(
            q >= width or p not in ("I", "X", "Y", "Z") for q, p in sites
        ):
            raise ValidationError("Sparse Pauli sites need unique valid wires and I/X/Y/Z labels.")
        object.__setattr__(self, "num_qubits", width)
        object.__setattr__(self, "sites", tuple(sorted((q, p) for q, p in sites if p != "I")))
        object.__setattr__(self, "coefficient", real(self.coefficient))


@dataclass(frozen=True)
class SparseHamiltonian:
    terms: tuple[SparsePauliString, ...]

    def __post_init__(self):
        try:
            terms = tuple(self.terms)
        except TypeError as exc:
            raise ValidationError(
                "A sparse Hamiltonian needs an iterable of sparse Pauli terms."
            ) from exc
        if (
            not terms
            or any(not isinstance(p, SparsePauliString) for p in terms)
            or len({p.num_qubits for p in terms}) != 1
        ):
            raise ValidationError(
                "A sparse Hamiltonian needs sparse Pauli terms of the same width."
            )
        object.__setattr__(self, "terms", terms)

    @property
    def num_qubits(self):
        return self.terms[0].num_qubits


def _pauli_terms(observable):
    if isinstance(observable, (Hamiltonian, SparseHamiltonian)):
        return observable.terms
    return (observable,)


def _pauli_sites(term):
    if isinstance(term, SparsePauliString):
        return term.sites
    return tuple((wire, pauli) for wire, pauli in enumerate(term.paulis) if pauli != "I")


def _dense_word(term):
    if isinstance(term, PauliString):
        return term.paulis
    word = ["I"] * term.num_qubits
    for wire, label in term.sites:
        word[wire] = label
    return "".join(word)


def _observable_payload(observable):
    def term(p):
        if isinstance(p, SparsePauliString):
            return {
                "num_qubits": p.num_qubits,
                "sites": [[q, axis] for q, axis in p.sites],
                "coefficient": p.coefficient,
            }
        return {"paulis": p.paulis, "coefficient": p.coefficient}

    if isinstance(observable, (Hamiltonian, SparseHamiltonian)):
        tag = "sparse_hamiltonian" if isinstance(observable, SparseHamiltonian) else "hamiltonian"
        return {"type": tag, "terms": [term(p) for p in observable.terms]}
    tag = "sparse_pauli" if isinstance(observable, SparsePauliString) else "pauli"
    return {"type": tag, **term(observable)}


def _observable_storage(observables):
    return sum(
        128 + (96 * len(t.sites) if isinstance(t, SparsePauliString) else len(t.paulis))
        for ob in observables
        for t in _pauli_terms(ob)
    )


def z_observables(num_qubits: int, *, max_memory_mb=256) -> tuple[PauliString, ...]:
    from ..compute.kernel import get_compute_kernel
    from ..errors import ResourceError
    from .core import integer

    n = integer(num_qubits, "num_qubits", 1)
    if n * (n + 160) > get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes:
        raise ResourceError(
            "Dense Z readouts exceed the memory budget. Select sites with SparsePauliString."
        )
    return tuple(PauliString("I" * q + "Z" + "I" * (n - q - 1)) for q in range(n))


def _linear_observable(observables, features, offset=0.0):
    """Combine weighted output terms before allocating simulation or error to them."""
    import math

    if not observables:
        raise ValidationError("At least one observable is required.")
    offset_val = real(offset)
    first = _pauli_terms(observables[0])[0]
    width = first.num_qubits if isinstance(first, SparsePauliString) else len(first.paulis)
    sparse = any(isinstance(o, (SparsePauliString, SparseHamiltonian)) for o in observables)
    identity = () if sparse else "I" * width
    summands = {identity: [offset_val]}
    for index, coefficient in features:
        coeff_val = real(coefficient)
        ob = observables[index]
        for term in _pauli_terms(ob):
            term_width = (
                term.num_qubits if isinstance(term, SparsePauliString) else len(term.paulis)
            )
            if term_width != width:
                raise ValidationError(
                    f"Cannot combine observables of width {width} and {term_width}."
                )
            if coeff_val:
                key = _pauli_sites(term) if sparse else term.paulis
                summands.setdefault(key, []).append(coeff_val * term.coefficient)
    try:
        if sparse:
            terms = tuple(
                SparsePauliString(width, sites, s)
                for sites, values in summands.items()
                if (s := math.fsum(values))
            )
            return SparseHamiltonian(terms or (SparsePauliString(width, (), 0.0),))
        terms = tuple(
            PauliString(word, s) for word, values in summands.items() if (s := math.fsum(values))
        )
    except (OverflowError, ValueError) as exc:
        raise ValidationError("Combined readout coefficients exceed finite precision.") from exc
    return Hamiltonian(terms or (PauliString(identity, 0.0),))
