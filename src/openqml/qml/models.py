"""Array-based supervised training over the existing native network trainers."""

from contextlib import contextmanager
from copy import deepcopy
from threading import RLock

import numpy as np

from .._random import resolve_seed
from .._shape import circuit_dimensions
from ..compute.kernel import _array_backend, compute_context, get_compute_kernel
from ..errors import ValidationError, _require_choice
from ..ir.core import integer
from ..ir.parameters import real
from ..runtime._dependencies import load_dependency as _require
from ._model_tasks import model_task
from .architecture import HybridArchitecture, QuantumCellSpec


def _numpy_chunks(value):
    """Bound validation temporaries for memmaps and noncontiguous array views."""
    kernel = get_compute_kernel()
    per_element = 2 * value.dtype.itemsize + 2
    budget = kernel.admit(1, 8, itemsize=per_element)
    size = max(1, int(budget * 2**20) // per_element)
    return np.nditer(
        value,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="K",
        buffersize=size,
    )


def _data(value, name, *, check_finite=True):
    backend = _array_backend(value)
    if backend == "torch":
        xp = _require("torch", "torch")
        valid = (
            not value.is_complex()
            and value.dtype != xp.bool
            and (not check_finite or bool(xp.isfinite(value).all()))
        )
    elif backend == "jax":
        xp = _require("jax.numpy", "jax")
        valid = (
            not np.issubdtype(value.dtype, np.complexfloating)
            and value.dtype != getattr(xp, "bool", np.bool_)
            and not np.issubdtype(value.dtype, np.bool_)
            and (not check_finite or bool(xp.isfinite(value).all()))
        )
    else:
        try:
            value = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(f"{name} must be a nonempty finite real array.") from exc
        valid = value.dtype.kind in "fiu" and (
            not check_finite or all(np.isfinite(chunk).all() for chunk in _numpy_chunks(value))
        )
    if not valid or value.ndim == 0 or 0 in value.shape:
        raise ValidationError(f"{name} must be a nonempty finite real array.")
    return value


class Model:
    """Fit/predict interface with one native parameter and optimizer owner.

    Accepts Python/NumPy arrays or arrays from the selected framework. Native
    modules and trainers remain accessible for custom objectives and stateful
    execution. Training frameworks load on fit, never on construction.
    """

    def __init__(
        self,
        input_features=None,
        output_features=None,
        *,
        task="regression",
        framework=None,
        hidden_features=None,
        depth=None,
        num_qubits=None,
        quantum_depth=None,
        lr=None,
        seed: int | None = None,
        device=None,
        backend="auto",
        architecture=None,
    ):
        seed = resolve_seed(seed)
        task_spec = model_task(task)
        if framework is None:
            framework = "jax" if backend == "jax" else "torch"
        _require_choice(framework, ("torch", "jax", "flax"), "Model framework")
        if (
            isinstance(backend, str)
            and backend in {"torch", "jax"}
            and backend != ("torch" if framework == "torch" else "jax")
        ):
            raise ValidationError("The native simulation backend must match the model framework.")
        if architecture is not None and not isinstance(architecture, HybridArchitecture):
            raise ValidationError("architecture must be a HybridArchitecture.")
        if architecture is not None and task_spec is not None:
            raise ValidationError("Registered model tasks create their own architecture.")
        self.input_features = (
            (None if architecture is None else architecture.input_features)
            if input_features is None
            else integer(input_features, "input_features", 1)
        )
        self.output_features = (
            (None if architecture is None else architecture.output_features)
            if output_features is None
            else integer(output_features, "output_features", 1)
        )
        self.hidden_features = (
            None if hidden_features is None else integer(hidden_features, "hidden_features", 1)
        )
        self.depth = None if depth is None else integer(depth, "depth", 1)
        self.num_qubits = None if num_qubits is None else integer(num_qubits, "num_qubits", 1)
        self.quantum_depth = (
            None if quantum_depth is None else integer(quantum_depth, "quantum_depth", 1)
        )
        if (
            task_spec is not None
            and self.num_qubits is not None
            and self.num_qubits < task_spec.min_qubits
        ):
            raise ValidationError(
                f"Model task {task!r} requires at least {task_spec.min_qubits} qubits."
            )
        self.lr, self.seed = (None if lr is None else real(lr)), integer(seed, "seed")
        if self.lr is not None and self.lr <= 0:
            raise ValidationError("lr must be positive.")
        if isinstance(device, bool):
            raise ValidationError("device must be a device specification or None.")
        self.task, self.framework, self.device, self.backend = (
            task,
            framework,
            None if device == "auto" else device,
            backend,
        )
        self.architecture = architecture
        self._task = task_spec
        self.module = self.trainer = self._task_plan = None
        self.history = []
        self.best_epoch = self.stopped_epoch = None
        self._rng = np.random.default_rng(self.seed)
        self._mode_lock = RLock()

    @contextmanager
    def _torch_inference(self):
        torch = _require("torch", "torch")
        with self._mode_lock:
            module = self.module
            modes = [(part, part.training) for part in module.modules()]
            try:
                module.eval()
                with torch.no_grad():
                    yield
            finally:
                for part, training in modes:
                    part.training = training

    def __getstate__(self):
        with self._mode_lock:
            state = self.__dict__.copy()
        state.pop("_mode_lock")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mode_lock = RLock()

    def _build(self, features, outputs, microbatch_size, *, like=None, parameter_dtypes=None):
        _require("torch" if self.framework == "torch" else "jax", self.framework)
        if self.framework != "torch":
            _require("optax", "jax")
        if self.framework == "flax":
            _require("flax", "flax")
        if self.architecture is None:
            width, depth = circuit_dimensions(features)
            minimum = self._task.min_qubits if self._task is not None else 1
            self.num_qubits = self.num_qubits or max(width, minimum)
            self.quantum_depth = self.quantum_depth or max(1, (self.num_qubits - 1).bit_length())
            self.hidden_features = self.hidden_features or max(features, outputs)
            self.depth = self.depth or depth
            if self._task is not None:
                self._task_plan = self._task.build(
                    dict(
                        input_features=features,
                        output_features=outputs,
                        hidden_features=self.hidden_features,
                        depth=self.depth,
                        num_qubits=self.num_qubits,
                        quantum_depth=self.quantum_depth,
                    )
                )
                self.architecture = self._task_plan.architecture()
            else:
                self.architecture = HybridArchitecture(
                    features,
                    outputs,
                    hidden_features=self.hidden_features,
                    depth=self.depth,
                    quantum=QuantumCellSpec(num_qubits=self.num_qubits, depth=self.quantum_depth),
                )
        elif self._task_plan is None and (
            self.architecture.input_features,
            self.architecture.output_features,
        ) != (
            features,
            outputs,
        ):
            raise ValidationError("Data dimensions differ from the supplied architecture.")
        parameters = self.architecture.initial_parameters(self.seed, dtype="float32")
        if self.lr is None:
            self.lr = float(1.0 / np.sqrt(sum(value.size for value in parameters.values())))
        self.input_features, self.output_features = features, outputs
        if self.framework == "torch":
            torch = _require("torch", "torch")
            input_device = like.device if isinstance(like, torch.Tensor) and like.is_cuda else None
            device = torch.device(
                self.device or input_device or ("cuda" if torch.cuda.is_available() else "cpu")
            )
            devices = (
                [torch.cuda.current_device() if device.index is None else device.index]
                if device.type == "cuda"
                else []
            )
            dtype = torch.float32 if parameter_dtypes is None else parameter_dtypes["stem_weight"]
            with torch.random.fork_rng(devices=devices):
                self.module = self.architecture.build(
                    "torch", device=device, backend=self.backend, dtype=dtype
                )
            with torch.no_grad():
                for name, parameter in self.module.values.items():
                    if parameter_dtypes is not None and parameter_dtypes[name] != parameter.dtype:
                        parameter = torch.nn.Parameter(parameter.to(parameter_dtypes[name]))
                        self.module.values[name] = parameter
                    parameter.copy_(
                        torch.as_tensor(parameters[name], dtype=parameter.dtype, device=device)
                    )
            self.trainer = self.module.trainer(lr=self.lr, microbatch_size=microbatch_size)
        else:
            jax, optax = _require("jax", self.framework), _require("optax", "jax")
            options = {"backend": self.backend}
            self.module = self.architecture.build(self.framework, **options)
            chosen = None
            if self.device is not None:
                platform = (
                    "gpu"
                    if str(self.device).split(":")[0] in {"gpu", "cuda"}
                    else str(self.device).split(":")[0]
                )
                try:
                    index = int(str(self.device).split(":")[1]) if ":" in str(self.device) else 0
                    if index < 0:
                        raise ValueError("negative device index")
                    chosen = jax.devices(platform)[index]
                except (IndexError, RuntimeError, ValueError) as exc:
                    raise ValidationError(
                        f"Requested JAX device is unavailable: {self.device}."
                    ) from exc
            elif _array_backend(like) == "jax":
                sharding = getattr(like, "sharding", None)
                if sharding is not None and len(sharding.device_set) == 1:
                    device = next(iter(sharding.device_set))
                    if device.platform == "gpu":
                        chosen = device
            parameters = (
                jax.device_put(parameters, chosen)
                if chosen is not None
                else jax.tree_util.tree_map(jax.numpy.asarray, parameters)
            )

            def loss(network, weights, batch):
                return self._loss(network(weights, batch[0]), batch[1])

            arguments = (
                {"variables": {"params": parameters}}
                if self.framework == "flax"
                else {"parameters": parameters}
            )
            self.trainer = self.module.trainer(
                optax.adam(self.lr), loss, microbatch_size=microbatch_size, **arguments
            )

    def _convert(self, value, *, labels=False):
        if self.framework == "torch":
            torch = _require("torch", "torch")
            like = next(self.module.parameters())
            if type(value).__module__.split(".")[0] in {"jax", "jaxlib"}:
                raise ValidationError("Pass Python/NumPy or PyTorch data to a PyTorch model.")
            if isinstance(value, np.ndarray) and (
                not value.flags.writeable or any(s < 0 for s in value.strides)
            ):
                value = value.copy()
            return torch.as_tensor(
                value, dtype=torch.int64 if labels else like.dtype, device=like.device
            )
        jax = _require("jax", self.framework)
        if type(value).__module__.split(".")[0] == "torch":
            raise ValidationError("Pass Python/NumPy or JAX data to a JAX/Flax model.")
        like = jax.tree_util.tree_leaves(self.trainer.parameters)[0]
        value = jax.numpy.asarray(value, dtype=jax.numpy.int32 if labels else like.dtype)
        return jax.device_put(value, like.sharding)

    def _loss(self, prediction, target):
        if self._task is not None:
            return self._task_plan.loss(prediction, target)
        if self.task == "classification":
            if target.shape != prediction.shape[:-1]:
                raise ValidationError(
                    "Classification targets must match the non-class output axes."
                )
            if self.architecture.has_terminal:
                from .generative import born_nll

                backend = "torch" if self.framework == "torch" else "jax"
                value = born_nll(prediction, target, backend=backend, reduction="none")
            elif self.framework == "torch":
                logp = prediction.log_softmax(dim=-1)
                value = -logp.gather(-1, target[..., None])[..., 0]
            else:
                jax = _require("jax", self.framework)
                logp = jax.nn.log_softmax(prediction, axis=-1)
                value = -jax.numpy.take_along_axis(logp, target[..., None], axis=-1)[..., 0]
        else:
            if target.shape == prediction.shape[:-1] and prediction.shape[-1] == 1:
                target = target[..., None]
            if target.shape != prediction.shape:
                raise ValidationError("Regression targets must match the model output shape.")
            value = (prediction - target) ** 2
        axes = tuple(range(1, value.ndim))
        if not axes:
            return value
        return value.mean(dim=axes) if self.framework == "torch" else value.mean(axis=axes)

    def _check_targets(self, x, y, outputs, *, features=None):
        features = self.input_features if features is None else features
        ndim = None if self._task is None else self._task.input_ndim
        if ndim is not None and x.ndim != ndim:
            raise ValidationError(self._task.input_error(self.task))
        if (
            x.ndim < 2
            or len(x) != len(y)
            or x.shape[-1] != features
            or 0 in x.shape
            or 0 in y.shape
        ):
            raise ValidationError("Inputs and targets must match the model's sample/feature axes.")
        prefix = (
            x.shape[:1]
            if self.architecture is not None and self.architecture.readout_pooling != "none"
            else x.shape[:-1]
        )
        if self.task == "classification":
            if y.shape != prefix:
                raise ValidationError("Classification labels must match the input sample axes.")
            module = type(y).__module__.split(".")[0]
            xp = (
                _require("torch", "torch")
                if module == "torch"
                else _require("jax.numpy", self.framework)
                if module in {"jax", "jaxlib"}
                else np
            )
            if module == "torch":
                integral = y.dtype != xp.bool and (
                    not xp.is_floating_point(y) or bool((y == y.floor()).all())
                )
            elif xp is np:
                integral = y.dtype.kind in "iu" or (
                    y.dtype.kind == "f"
                    and all((chunk == np.floor(chunk)).all() for chunk in _numpy_chunks(y))
                )
            else:
                integral = (
                    y.dtype != getattr(xp, "bool", np.bool_)
                    and not np.issubdtype(y.dtype, np.bool_)
                    and bool((y == xp.floor(y)).all())
                )
            if not integral or int(y.min()) < 0 or int(y.max()) >= outputs:
                raise ValidationError("Classification labels must be integers in the class range.")
        elif y.shape != prefix + (outputs,) and not (outputs == 1 and y.shape == prefix):
            raise ValidationError("Targets must match the model's sample and output axes.")

    def _snapshot(self):
        trainer = self.trainer
        if self.framework == "torch":
            state = deepcopy(trainer.state_dict())
        else:
            jax = _require("jax", self.framework)
            state = (
                jax.tree_util.tree_map(lambda x: x.copy(), trainer.parameters),
                jax.tree_util.tree_map(lambda x: x.copy(), trainer.optimizer_state),
                trainer.updates,
                trainer.attempts,
                trainer.model,
            )
        return state, deepcopy(self._rng.bit_generator.state)

    def _restore(self, snapshot):
        state, rng = snapshot
        if self.framework == "torch":
            self.trainer.load_state_dict(state)
        else:
            (
                self.trainer.parameters,
                self.trainer.optimizer_state,
                self.trainer.updates,
                self.trainer.attempts,
                self.trainer.model,
            ) = state
            self.trainer._compiled = self.trainer._compiled_model = None
        self._rng.bit_generator.state = rng

    def evaluate(self, inputs, targets, *, batch_size=256):
        """Mean task loss in bounded batches, with native evaluation semantics."""
        if self.trainer is None:
            raise ValidationError("Call fit before evaluate.")
        x, y = _data(inputs, "inputs"), _data(targets, "targets")
        self._check_targets(x, y, self.output_features)
        size = integer(batch_size, "batch_size", 1)

        def accumulate():
            result = 0.0
            for start in range(0, len(x), size):
                batch = self._convert(x[start : start + size])
                prediction = (
                    self.module(batch)
                    if self.framework == "torch"
                    else self.trainer.model(self.trainer.parameters, batch)
                )
                target = self._convert(
                    y[start : start + size], labels=self.task == "classification"
                )
                result += float(self._loss(prediction, target).mean()) * len(batch)
            return result

        if self.framework == "torch":
            with self._torch_inference():
                total = accumulate()
        else:
            total = accumulate()
        value = total / len(x)
        if not np.isfinite(value):
            raise ValidationError("Evaluation loss must be finite.")
        return value

    def fit(
        self,
        inputs,
        targets,
        *,
        epochs=1,
        batch_size=None,
        microbatch_size=None,
        shuffle=False,
        validation_data=None,
        patience=None,
        min_delta=0,
        restore_best=True,
    ):
        """Train with optional held-out loss monitoring and full-state early stopping.

        patience counts epochs without a min_delta improvement. With patience
        and restore_best=True, restore parameters, optimizer, counters and RNG
        to the best validation epoch. History retains every attempted epoch.
        """
        x, y = _data(inputs, "inputs"), _data(targets, "targets")
        epochs, size = (
            integer(epochs, "epochs", 1),
            integer(len(x) if batch_size is None else batch_size, "batch_size", 1),
        )
        micro = size if microbatch_size is None else integer(microbatch_size, "microbatch_size", 1)
        minimum = real(min_delta)
        if minimum < 0 or type(restore_best) is not bool:
            raise ValidationError("min_delta must be nonnegative and restore_best boolean.")
        if patience is not None:
            patience = integer(patience, "patience", 1)
            if validation_data is None:
                raise ValidationError("Early stopping requires validation_data=(inputs, targets).")
        validation = None
        if validation_data is not None:
            if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
                raise ValidationError("validation_data must contain inputs and targets.")
            validation = tuple(_data(v, "validation data") for v in validation_data)
        if x.ndim < 2 or x.shape[0] != y.shape[0] or type(shuffle) is not bool:
            raise ValidationError("Inputs need [...,features] and matching target sample counts.")
        features = self.input_features or x.shape[-1]
        if x.shape[-1] != features:
            raise ValidationError("Input feature width differs from the model.")
        if self.task == "classification":
            outputs = self.output_features or max(2, int(y.max()) + 1)
        elif y.ndim == 1 or y.shape == x.shape[:-1]:
            outputs = self.output_features or 1
        else:
            outputs = self.output_features or y.shape[-1]
        # Check all labels before creating an optimizer or applying an update.
        self._check_targets(x, y, outputs, features=features)
        if validation is not None:
            self._check_targets(*validation, outputs, features=features)
        if self.trainer is None:
            self._build(features, outputs, micro, like=x)
        elif self.framework == "torch":
            self.trainer.microbatch_size = micro
        elif self.trainer.options.get("microbatch_size") != micro:
            self.trainer.options["microbatch_size"] = micro
            self.trainer._compiled_model = None
        best, stale, snapshot = float("inf"), 0, None
        self.best_epoch = self.stopped_epoch = None
        for _ in range(epochs):
            order = self._rng.permutation(len(x)) if shuffle else None
            total, accepted, samples = 0.0, 0, 0
            for start in range(0, len(x), size):
                indices = (
                    slice(start, min(start + size, len(x)))
                    if order is None
                    else order[start : start + size]
                )
                batch = (
                    self._convert(x[indices]),
                    self._convert(y[indices], labels=self.task == "classification"),
                )
                if self.framework == "torch":
                    with self._mode_lock:
                        metrics = self.trainer.step(
                            batch, lambda network, b: self._loss(network(b[0]), b[1])
                        )
                else:
                    metrics = self.trainer.step(batch)
                loss = float(metrics["loss"])
                if not bool(metrics["skipped"]) and np.isfinite(loss):
                    count = len(batch[0])
                    total += loss * count
                    samples += count
                    accepted += 1
            row = {"loss": total / samples if samples else None, "updates": accepted}
            if validation is not None:
                row["val_loss"] = self.evaluate(*validation, batch_size=size)
            self.history.append(row)
            if validation is not None:
                if row["val_loss"] < best - minimum:
                    best, stale = row["val_loss"], 0
                    self.best_epoch = len(self.history)
                    if patience is not None and restore_best:
                        snapshot = self._snapshot()
                else:
                    stale += 1
                if patience is not None and stale >= patience:
                    self.stopped_epoch = len(self.history)
                    break
        if snapshot is not None:
            self._restore(snapshot)
        return self

    def _prediction_inputs(self, inputs, *, check_finite):
        if self.trainer is None:
            raise ValidationError("Call fit before predict.")
        x = _data(inputs, "inputs", check_finite=check_finite)
        ndim = None if self._task is None else self._task.input_ndim
        if ndim is not None and x.ndim not in {ndim - 1, ndim}:
            raise ValidationError(self._task.input_error(self.task, allow_single=True))
        if x.shape[-1] != self.input_features:
            raise ValidationError("Input feature width differs from the fitted model.")
        sample_rank = 1
        for op in self.architecture.operator_specs:
            if op.kind == "convolution":
                sample_rank = op.config["spatial_dims"] + 1
                break
            if op.kind in {"attention", "state-attention", "quantum-memory", "born-memory"}:
                sample_rank = 2
        single = x.ndim == (sample_rank if ndim is None else ndim - 1)
        return (x[None, ...] if single else x), single

    def _iter_predict_raw(self, x, batch_size, *, output=None, as_numpy=True, check_input=True):
        size = integer(batch_size, "batch_size", 1)
        kernel = get_compute_kernel()
        for start in range(0, len(x), size):
            # Never retain a context override or eval/no_grad mode across yield.
            with compute_context(kernel=kernel):
                batch = x[start : start + size]
                if check_input:
                    batch = _data(batch, "inputs")
                if self.framework == "torch":
                    with self._torch_inference():
                        value = self.module(self._convert(batch))
                        result = value.detach()
                        if as_numpy:
                            torch = _require("torch", "torch")
                            result = result.cpu()
                            if result.dtype == torch.bfloat16:
                                result = result.float()
                            result = result.numpy()
                else:
                    result = self.trainer.model(self.trainer.parameters, self._convert(batch))
                    if as_numpy:
                        result = np.asarray(result)
                result = kernel.finite(result)
                if output is not None:
                    result = self._decode_prediction(result, output)
            yield result

    def _predict_raw(self, inputs, batch_size, *, as_numpy=True):
        # Eager calls validate all inputs before producing a result. The iterator
        # instead validates each batch as it is consumed.
        if type(as_numpy) is not bool:
            raise ValidationError("as_numpy must be boolean.")
        x, single = self._prediction_inputs(inputs, check_finite=True)
        parts = tuple(self._iter_predict_raw(x, batch_size, as_numpy=as_numpy, check_input=False))
        if len(parts) == 1:
            result = parts[0]
        elif as_numpy:
            result = np.concatenate(parts)
        elif self.framework == "torch":
            result = _require("torch", "torch").cat(parts)
        else:
            result = _require("jax.numpy", "jax").concatenate(parts)
        return result[0] if single else result

    def _decode_prediction(self, raw, output):
        if self._task is not None:
            return self._task_plan.predict(raw, output)
        if output == "probabilities":
            if self.architecture.has_terminal:
                return raw
            backend = _array_backend(raw)
            if backend == "torch":
                return raw.softmax(dim=-1)
            if backend == "jax":
                return _require("jax", "jax").nn.softmax(raw, axis=-1)
            p = np.exp(raw - np.max(raw, axis=-1, keepdims=True))
            return p / p.sum(axis=-1, keepdims=True)
        if self.task == "classification":
            return raw.argmax(dim=-1) if _array_backend(raw) == "torch" else raw.argmax(axis=-1)
        return raw[..., 0] if self.output_features == 1 else raw

    def iter_predict(self, inputs, *, batch_size=256, output="prediction", as_numpy=True):
        """Yield prediction batches, with optional framework-native device arrays.

        output is 'prediction', 'probabilities' (classification), or 'quantiles'
        (forecast). A single input retains a length-one batch axis. Validation
        is lazy: a later invalid batch can fail after earlier batches were used.
        The caller must keep inputs and model weights stable while iterating.
        """
        outputs = (
            self._task.outputs
            if self._task is not None
            else ("prediction", "probabilities")
            if self.task == "classification"
            else ("prediction",)
        )
        if output not in outputs:
            raise ValidationError("Select an output supported by the model task.")
        if type(as_numpy) is not bool:
            raise ValidationError("as_numpy must be boolean.")
        x, _ = self._prediction_inputs(inputs, check_finite=False)
        yield from self._iter_predict_raw(x, batch_size, output=output, as_numpy=as_numpy)

    def predict(self, inputs, *, batch_size=256, as_numpy=True):
        """Predict in batches. Use as_numpy=False to keep results on the model device."""
        return self._decode_prediction(
            self._predict_raw(inputs, batch_size, as_numpy=as_numpy), "prediction"
        )

    def predict_proba(self, inputs, *, batch_size=256, as_numpy=True):
        if self.task != "classification":
            raise ValidationError("predict_proba requires a classification model.")
        return self._decode_prediction(
            self._predict_raw(inputs, batch_size, as_numpy=as_numpy), "probabilities"
        )

    def predict_quantiles(self, inputs, *, batch_size=256, as_numpy=True):
        if self._task is None or "quantiles" not in self._task.outputs:
            raise ValidationError("predict_quantiles requires a forecast model.")
        return self._decode_prediction(
            self._predict_raw(inputs, batch_size, as_numpy=as_numpy), "quantiles"
        )

    def save(self, path):
        """Atomically save configuration, training state, history and shuffle RNG."""
        from ._checkpoint import save_model

        return save_model(self, path)

    @classmethod
    def load(cls, path, *, device=None, backend="auto", max_bytes=256 * 2**20):
        """Restore a fitted model, optionally selecting a new device/backend."""
        from ._checkpoint import load_model

        return load_model(cls, path, device=device, backend=backend, max_bytes=max_bytes)
