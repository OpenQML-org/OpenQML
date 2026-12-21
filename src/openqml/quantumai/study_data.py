"""Explicit training and evaluation inputs for text and relation studies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral


def _index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Labels and graph indices must be nonnegative integers.")
    return int(value)


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Study inputs must be nonempty strings.")
    return value


@dataclass(frozen=True, slots=True)
class TextStudyData:
    """Labelled splits and independent probes. Labels begin at zero."""

    training: Sequence[tuple[str, int]]
    evaluation: Sequence[tuple[str, int]]
    order_pairs: Sequence[tuple[str, str]]
    entailment_triples: Sequence[tuple[str, str, str]] = ()
    domain_names: Sequence[str] = ()

    def __post_init__(self) -> None:
        for name in ("training", "evaluation"):
            rows = tuple((_text(t), _index(y)) for t, y in getattr(self, name))
            if not rows:
                raise ValueError(f"{name} cannot be empty.")
            object.__setattr__(self, name, rows)
        labels = {y for _, y in self.training}
        if labels != set(range(len(labels))) or any(y not in labels for _, y in self.evaluation):
            raise ValueError(
                "Training labels must be contiguous from zero and cover the evaluation labels."
            )
        if not self.order_pairs:
            raise ValueError("At least one order probe is required.")
        for name, size in (("order_pairs", 2), ("entailment_triples", 3)):
            rows = getattr(self, name)
            if any(isinstance(row, str) or len(row) != size for row in rows):
                raise ValueError(f"{name} entries require {size} strings.")
            object.__setattr__(self, name, tuple(tuple(_text(t) for t in row) for row in rows))
        names = tuple(_text(t) for t in self.domain_names) or tuple(map(str, range(len(labels))))
        if len(names) != len(labels):
            raise ValueError("Supply one domain name per training label.")
        object.__setattr__(self, "domain_names", names)

    def check_classes(self, count: int, *, entailment: bool = False) -> None:
        if len(self.domain_names) != count:
            raise ValueError(f"The selected measurement has {count} classes.")
        if entailment and not self.entailment_triples:
            raise ValueError("This study requires entailment triples.")


@dataclass(frozen=True, slots=True)
class RelationStudyData:
    """Graph triples for training, path and analogy probes for evaluation."""

    positive: Sequence[tuple[int, int, int]]
    negative: Sequence[tuple[int, int, int]]
    multihop: Sequence[tuple[int, Sequence[int], int]]
    analogies: Sequence[tuple[int, int, int, int]]

    def __post_init__(self) -> None:
        if not all((self.positive, self.negative, self.multihop, self.analogies)):
            raise ValueError("Both training sets and both evaluation sets are required.")
        for name in ("positive", "negative"):
            object.__setattr__(
                self,
                name,
                tuple((_index(h), _index(r), _index(t)) for h, r, t in getattr(self, name)),
            )
        edges = (*self.positive, *self.negative)
        entities = {e for h, _, t in edges for e in (h, t)}
        relations = {r for _, r, _ in edges}
        if entities != set(range(len(entities))) or relations != set(range(len(relations))):
            raise ValueError("Entity and relation indices must be contiguous from zero.")
        paths = tuple(
            (_index(h), tuple(map(_index, path)), _index(t)) for h, path, t in self.multihop
        )
        analogies = tuple(
            (_index(a), _index(b), _index(c), _index(d)) for a, b, c, d in self.analogies
        )
        if any(
            h not in entities or t not in entities or not chain or not set(chain) <= relations
            for h, chain, t in paths
        ) or any(not set(row) <= entities for row in analogies):
            raise ValueError(
                "Evaluation probes must use known entities and nonempty paths of known relations."
            )
        object.__setattr__(self, "multihop", paths)
        object.__setattr__(self, "analogies", analogies)

    @property
    def dimensions(self) -> tuple[int, int]:
        edges = (*self.positive, *self.negative)
        return 1 + max(max(h, t) for h, _, t in edges), 1 + max(r for _, r, _ in edges)
