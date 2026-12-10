"""Shape-specialized GEMMs and demand-driven, slice-dependent subtree reuse."""

from dataclasses import dataclass

from ..errors import ValidationError
from .kernel import _torch_compiling, get_compute_kernel


@dataclass(frozen=True)
class ContractionKernel:
    left_axes: tuple
    right_axes: tuple
    left_rank: int
    right_rank: int
    m: int
    k: int
    n: int
    output_rank: int

    @classmethod
    def compile(cls, la, lb, shared):
        la, lb, shared = tuple(la), tuple(lb), tuple(shared)
        set_la, set_lb, set_shared = set(la), set(lb), set(shared)
        if len(set_la) != len(la) or len(set_lb) != len(lb) or len(set_shared) != len(shared):
            raise ValidationError(
                "Contraction indices must be unique within each operand and shared set."
            )
        if not set_shared.issubset(set_la & set_lb):
            raise ValidationError("Shared contraction indices must appear in both operands.")
        names = {label: i for i, label in enumerate(dict.fromkeys(la + lb))}
        signature = tuple(tuple(names[x] for x in row) for row in (la, lb, shared))
        return get_compute_kernel().plan(
            "contraction", signature, lambda: cls._compile(la, lb, shared)
        )

    @classmethod
    def _compile(cls, la, lb, shared):
        a, b = tuple(x for x in la if x not in shared), tuple(x for x in lb if x not in shared)
        return cls(
            tuple(la.index(x) for x in a + shared),
            tuple(lb.index(x) for x in shared + b),
            len(la),
            len(lb),
            1 << len(a),
            1 << len(shared),
            1 << len(b),
            len(a) + len(b),
        )

    def matrix_views(self, left, right, ops):
        na, nb = left.ndim - self.left_rank, right.ndim - self.right_rank
        pa = tuple(range(na)) + tuple(na + i for i in self.left_axes)
        pb = tuple(range(nb)) + tuple(nb + i for i in self.right_axes)
        left = ops.transpose(left, pa).reshape(left.shape[:na] + (self.m, self.k))
        right = ops.transpose(right, pb).reshape(right.shape[:nb] + (self.k, self.n))
        return left, right

    def apply(self, left, right, ops):
        if (
            ops.backend == "torch"
            and left.is_cuda
            and not _torch_compiling()
            and self.k <= 8
            and self.output_rank <= 24
            and self.m * self.n >= 128
            and left.dtype == right.dtype
            and left.is_complex()
        ):
            from ..sim._device_ops import apply_device_contraction, supports_device_kernel

            if supports_device_kernel(left, right, ops.xp):
                batch = ops.broadcast_shape(
                    tuple(left.shape[: left.ndim - self.left_rank]),
                    tuple(right.shape[: right.ndim - self.right_rank]),
                )
                ops.kernel._workspace((left, right), batch + (self.m, self.n))
                return apply_device_contraction(self, left, right, ops)
        left, right = self.matrix_views(left, right, ops)
        value = ops.matmul(left, right)
        return value.reshape(value.shape[:-2] + (2,) * self.output_rank)


@dataclass(frozen=True, eq=False, init=False)
class ContractionProgram:
    """One immutable topology; only numerical values live in a forward-local cache."""

    keys: tuple
    masks: tuple
    selectors: tuple
    kernels: tuple
    steps: tuple
    input_count: int

    def __init__(self, graph, namespace, intern):
        desc, original, _, steps, sliced, _, _, _ = graph
        slots = {index: i for i, index in enumerate(sliced)}
        keys, masks, selectors = [], [], []

        def identity(signature):
            if signature not in intern:
                intern[signature] = len(intern)
            return intern[signature]

        for (kind, op, bra), row in zip(desc, original, strict=True):
            value = (op.name, op.params, op.matrix) if kind == "gate" else op
            origin = (kind, value, bra if kind == "gate" else False, len(row))
            selector = tuple(slots.get(i, -1) for i in row)
            dependent = tuple(i for i in selector if i >= 0)
            signature = ("sliced", namespace, origin, selector) if dependent else ("input", origin)
            keys.append(identity(signature))
            masks.append(sum(1 << i for i in set(dependent)))
            selectors.append(selector)
        kernels = []
        for a, b, la, lb, shared, _ in steps:
            kernel = ContractionKernel.compile(la, lb, shared)
            kernels.append(kernel)
            keys.append(identity(("contract", keys[a], keys[b], kernel)))
            masks.append(masks[a] | masks[b])
        object.__setattr__(self, "keys", tuple(keys))
        object.__setattr__(self, "masks", tuple(masks))
        object.__setattr__(self, "selectors", tuple(selectors))
        object.__setattr__(self, "kernels", tuple(kernels))
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "input_count", len(desc))

    def select(self, node, value, assignment):
        if not self.masks[node]:
            return value
        selector = self.selectors[node]
        return value[
            (slice(None),) * (value.ndim - len(selector))
            + tuple((assignment >> bit) & 1 if bit >= 0 else slice(None) for bit in selector)
        ]

    def run(self, raw, assignment, cache, ops, statistics=None):
        root = self.input_count + len(self.steps) - 1
        pending, values = [(root, False)], {}
        while pending:
            node, ready = pending.pop()
            leaf = node < self.input_count
            key = ("tree", self.keys[node], assignment & self.masks[node])
            cached = None if leaf else cache.get(key)
            if cached is not None:
                values[node] = cached
                if statistics is not None:
                    statistics["subtree_cache_hits"] += 1
                continue
            if leaf:
                values[node] = self.select(node, raw[node], assignment)
            elif ready:
                k = node - self.input_count
                a, b = self.steps[k][:2]
                value = self.kernels[k].apply(values.pop(a), values.pop(b), ops)
                values[node] = value
                cache.put(key, value)
                if statistics is not None:
                    statistics["contractions_executed"] += 1
            else:
                a, b = self.steps[node - self.input_count][:2]
                pending.extend(((node, True), (b, False), (a, False)))
        return values[root]

    def run_flat(self, raw, assignment, ops, statistics=None):
        """Execute precompiled slots without per-node dictionaries or tree walks."""
        values = [None] * (self.input_count + len(self.steps))
        for node, value in enumerate(raw):
            values[node] = self.select(node, value, assignment)
        for k, ((a, b, *_), kernel) in enumerate(zip(self.steps, self.kernels, strict=True)):
            value = kernel.apply(values[a], values[b], ops)
            values[a] = values[b] = None
            values[self.input_count + k] = value
        if statistics is not None:
            statistics["contractions_executed"] += len(self.steps)
        return values[-1]
