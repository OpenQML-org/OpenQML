"""Registered model plans, resolved from trusted names in model checkpoints."""

from dataclasses import dataclass
from importlib import import_module
from threading import RLock

from ..errors import ValidationError
from ..ir.core import integer


@dataclass(frozen=True)
class _Task:
    factory: object
    input_ndim: int | None
    min_qubits: int
    outputs: tuple
    input_axes: tuple[str, ...] = ()

    def input_error(self, task, *, allow_single=False):
        name = task.capitalize()
        if self.input_axes:
            batched = f"[{', '.join(self.input_axes)}]"
            if allow_single:
                single = f"[{', '.join(self.input_axes[1:])}]"
                return f"{name} inputs need {single} or {batched}."
            return f"{name} inputs must have shape {batched}."
        ndim = self.input_ndim
        dimensions = f"{ndim - 1} or {ndim}" if allow_single else str(ndim)
        return f"{name} inputs require {dimensions} dimensions."

    def build(self, config):
        fields = {
            name: integer(config[name], name, self.min_qubits if name == "num_qubits" else 1)
            for name in (
                "input_features",
                "output_features",
                "hidden_features",
                "depth",
                "num_qubits",
                "quantum_depth",
            )
        }
        plan = self.factory(fields)
        for name in ("architecture", "loss", "predict", "validate_architecture"):
            if not callable(getattr(plan, name, None)):
                raise ValidationError(f"Registered model plans must implement {name}().")
        return plan


def _forecast(config):
    return import_module("openqml.finance.models")._forecast_task(config)


_STANDARD = frozenset(("regression", "classification"))
_TASKS = {
    "forecast": _Task(_forecast, 3, 2, ("prediction", "quantiles"), ("batch", "time", "features"))
}
_LOCK = RLock()


def register_model_task(name, factory, *, input_ndim=None, min_qubits=1, outputs=("prediction",)):
    """Register a model and checkpoint plan factory in the current process.

    The factory receives input_features, output_features, hidden_features,
    depth, num_qubits and quantum_depth in a mapping. Its plan supplies
    architecture(), loss(prediction, target), predict(raw, output) and
    validate_architecture(saved). Register the same implementation before
    loading its checkpoints.
    """
    if not isinstance(name, str) or not name or not callable(factory):
        raise ValidationError("Provide a task name and a model plan factory.")
    if input_ndim is not None:
        input_ndim = integer(input_ndim, "input_ndim", 2)
    min_qubits = integer(min_qubits, "min_qubits", 1)
    if (
        not isinstance(outputs, (tuple, list))
        or not all(isinstance(item, str) and item for item in outputs)
        or "prediction" not in outputs
        or len(set(outputs)) != len(outputs)
    ):
        raise ValidationError("Provide unique output names including prediction.")
    with _LOCK:
        if name in _STANDARD or name in _TASKS:
            raise ValidationError(f"Model task {name!r} is already registered.")
        _TASKS[name] = _Task(factory, input_ndim, min_qubits, tuple(outputs))


def model_task(name):
    if not isinstance(name, str):
        raise ValidationError("Model task must be a registered name.")
    if name in _STANDARD:
        return None
    with _LOCK:
        task = _TASKS.get(name)
    if task is None:
        raise ValidationError(f"Model task {name!r} is not registered.")
    return task
