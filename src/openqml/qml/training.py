"""Depth curricula and optimizers whose inactive stage state remains untouched."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ..errors import ValidationError
from ..ir.core import integer


def select_network_input(batch, input_features, selector=None):
    """Select structured model inputs without treating graph indices as features."""
    if selector is not None:
        return selector(batch)
    if isinstance(batch, Mapping):
        if "nodes" in batch or "x" in batch:
            return batch
        if "inputs" in batch:
            return batch["inputs"]
        values = batch.values()
    elif isinstance(batch, (list, tuple)):
        values = batch
    else:
        return (
            batch if getattr(batch, "ndim", 0) > 1 and batch.shape[-1] == input_features else None
        )
    for value in values:
        found = select_network_input(value, input_features)
        if found is not None:
            return found
    return None


def _batch_rows(leaves, input_features):
    """Infer circuit rows from feature tensors, independent of batch key order."""
    if not leaves or any(getattr(x, "ndim", 0) < 1 for x in leaves):
        raise ValidationError("Batch tensors need a shared nonempty sample dimension.")
    samples = leaves[0].shape[0]
    if samples < 1 or any(x.shape[0] != samples for x in leaves):
        raise ValidationError("Batch tensors need the same nonempty sample dimension.")
    rows = max(
        [samples] + [math.prod(x.shape[:-1]) for x in leaves if x.shape[-1] == input_features]
    )
    return rows, samples


@dataclass(frozen=True)
class DepthSchedule:
    stages: tuple

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.stages)
        if not rows or any(len(row) != 2 for row in rows):
            raise ValidationError("DepthSchedule requires (successful_updates, active_depth) rows.")
        for update, depth in rows:
            integer(update, "successful_updates", 0)
            integer(depth, "active_depth", 0)
        if rows[0][0] != 0 or any(
            b[0] <= a[0] or b[1] < a[1] for a, b in zip(rows, rows[1:], strict=False)
        ):
            raise ValidationError("Depth schedules start at update zero and grow monotonically.")
        object.__setattr__(self, "stages", rows)

    def depth_at(self, updates):
        updates = integer(updates, "successful_updates", 0)
        return next(depth for step, depth in reversed(self.stages) if updates >= step)


class StagewiseOptimizer:
    """Optax-compatible grouping with independent activation ages per block.

    Inactive updates are zero and their optimizer states are returned unchanged,
    including Adam moments and bias-correction counters. Shared layers continue
    training. Use a new wrapper at each curriculum boundary with the same state.
    """

    def __init__(self, architecture, optimizer, active_depth):
        if not callable(getattr(optimizer, "init", None)) or not callable(
            getattr(optimizer, "update", None)
        ):
            raise ValidationError("Provide an optimizer implementing init/update.")
        self.architecture, self.optimizer = architecture, optimizer
        self.active_depth = architecture.active(active_depth)
        self.groups = {
            group: tuple(p.name for p in architecture.parameters if p.group == group)
            for group in ("shared", *(f"block_{i}" for i in range(architecture.depth)))
        }

    def init(self, parameters):
        self.architecture.validate_parameters(parameters)
        try:
            return {
                group: self.optimizer.init({name: parameters[name] for name in names})
                for group, names in self.groups.items()
            }
        except (TypeError, ValueError, KeyError):
            # Fixed Optax masks/labels are defined against the entire tree.
            # Keep one independent state per stage while retaining that layout.
            state = self.optimizer.init(parameters)
            return {"full_tree": dict.fromkeys(self.groups, state)}

    def update(self, gradients, state, parameters=None):
        import jax
        import jax.numpy as jnp

        if parameters is None:
            raise ValidationError("Stagewise updates require the current parameters.")
        full_tree = "full_tree" in state
        if full_tree:
            state = state["full_tree"]
        updates, next_state = {}, {}
        for group, names in self.groups.items():
            if group != "shared" and int(group.split("_")[1]) >= self.active_depth:
                updates.update({name: jnp.zeros_like(gradients[name]) for name in names})
                next_state[group] = state[group]
            else:
                if full_tree:
                    selected = frozenset(names)
                    local_gradients = jax.tree_util.tree_map_with_path(
                        lambda path, g: g
                        if path and getattr(path[0], "key", None) in selected
                        else jnp.zeros_like(g),
                        gradients,
                    )
                    local_parameters = parameters
                else:
                    local_gradients = {name: gradients[name] for name in names}
                    local_parameters = {name: parameters[name] for name in names}
                local, next_state[group] = self.optimizer.update(
                    local_gradients,
                    state[group],
                    local_parameters,
                )
                updates.update((name, local[name]) for name in names)
        structured_updates = jax.tree_util.tree_map_with_path(
            lambda path, _: updates[path[0].key],
            gradients,
        )
        return structured_updates, {"full_tree": next_state} if full_tree else next_state
