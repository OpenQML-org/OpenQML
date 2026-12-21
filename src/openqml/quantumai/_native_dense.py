"""Dense complex128 operations used by the HQ-QID studies."""

import numpy as np

from ..errors import BackendError, MissingDependencyError, _require_choice


def adjoint(matrix):
    return matrix.conj().swapaxes(-1, -2)


def hermitian(matrix):
    return 0.5 * (matrix + adjoint(matrix))


def trace(matrix):
    return matrix.diagonal(0, -2, -1).sum(axis=-1)


class DenseQuantumKernels:
    def __init__(self, backend):
        self.backend = _require_choice(backend, ("auto", "cpu", "cuda", "numpy"), "backend")
        self.xp = np
        self.device = None
        self._cpu = None
        self._use_triton = False
        if self.backend == "auto":
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None and torch.version.cuda is not None and torch.cuda.is_available():
                self.xp = torch
                self.device = torch.device("cuda", torch.cuda.current_device())
                self.backend = "cuda"
                try:
                    from ..sim._device_ops import _has_triton

                    self._use_triton = bool(
                        _has_triton() and torch.cuda.get_device_capability()[0] >= 8
                    )
                except Exception:
                    self._use_triton = False
            else:
                try:
                    from ..sim import _cpu_kernels
                except ImportError:
                    _cpu_kernels = None
                if hasattr(_cpu_kernels, "small_complex_matmul"):
                    self._cpu = _cpu_kernels
                    self.backend = "cpu"
                else:
                    self.backend = "numpy"
        elif self.backend == "cpu":
            try:
                from ..sim import _cpu_kernels
            except ImportError:
                _cpu_kernels = None
            if hasattr(_cpu_kernels, "small_complex_matmul"):
                self._cpu = _cpu_kernels
                self.backend = "cpu"
            else:
                raise BackendError("The OpenQML C99 extension is required for backend='cpu'.")
        elif self.backend == "cuda":
            try:
                import torch
            except ImportError as exc:
                raise MissingDependencyError(
                    "Install 'openqml[gpu]' to use the Quantum AI CUDA backend."
                ) from exc

            if torch.version.cuda is None or not torch.cuda.is_available():
                raise BackendError("The Quantum AI CUDA backend requires an available NVIDIA GPU.")
            self.xp = torch
            self.device = torch.device("cuda", torch.cuda.current_device())
            try:
                from ..sim._device_ops import _has_triton

                self._use_triton = bool(
                    _has_triton() and torch.cuda.get_device_capability()[0] >= 8
                )
            except Exception:
                self._use_triton = False

    def array(self, matrix):
        if self.device is None:
            return np.asarray(matrix, dtype=np.complex128)
        return self.xp.as_tensor(matrix, dtype=self.xp.complex128, device=self.device)

    def host(self, array):
        if self.device is None:
            return array
        return array.detach().resolve_conj().resolve_neg().cpu().numpy()

    def eye(self, dim):
        if self.device is None:
            return np.eye(dim, dtype=np.complex128)
        return self.xp.eye(dim, dtype=self.xp.complex128, device=self.device)

    def matmul(self, left, right):
        rows, inner = left.shape[-2:]
        cols = right.shape[-1]
        if self.backend == "numpy" or not (rows and cols and 0 < inner <= 32):
            return left @ right

        batch = np.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        shape = batch + (rows, cols)

        def pack(value):
            prefix = value.shape[:-2]
            if prefix != batch and any(size != 1 for size in prefix):
                value = self.xp.broadcast_to(value, batch + value.shape[-2:])
            return value.reshape(-1, *value.shape[-2:])

        left, right = pack(left), pack(right)
        if self._cpu is not None:
            out = np.empty(shape, dtype=np.complex128)
            self._cpu.small_complex_matmul(
                np.ascontiguousarray(left),
                np.ascontiguousarray(right),
                out.reshape(-1, rows, cols),
                True,
            )
        elif self._use_triton:
            from ..sim._triton_kernels import launch_small_complex_matmul

            out = launch_small_complex_matmul(left, right)
        else:
            return (left @ right).reshape(shape)
        return out.reshape(shape)

    def sandwich(self, matrix, density):
        return self.matmul(self.matmul(matrix, density), adjoint(matrix))

    def kraus(self, states, operators):
        terms = self.sandwich(operators, states[..., None, :, :])
        return hermitian(terms.sum(axis=-3))

    def born(self, states, effects):
        """Born probabilities for density operators and Hermitian effects."""
        dim = states.shape[-1]
        if hasattr(self._cpu, "born_readout") and min(states.size, effects.size) <= 8 * dim**2:
            batch = np.require(states, dtype=np.complex128, requirements=["C", "A"]).reshape(
                -1, dim, dim
            )
            povm = np.require(effects, dtype=np.complex128, requirements=["C", "A"]).reshape(
                -1, dim, dim
            )
            out = np.empty((len(batch), len(povm)), dtype=np.float64)
            self._cpu.born_readout(batch, povm, out)
            return out
        return self.matmul(
            states.reshape(-1, dim * dim),
            effects.swapaxes(-1, -2).reshape(-1, dim * dim).T,
        ).real

    def overlap_gram(self, rows):
        if self._cpu is not None:
            out = np.empty((len(rows), len(rows)), dtype=np.complex128)
            self._cpu.state_overlap_gram(np.ascontiguousarray(rows), out, True)
            return out
        if self.device is not None:
            if self._use_triton:
                from ..sim._triton_kernels import launch_state_overlap_gram

                return launch_state_overlap_gram(rows)
            return rows.conj() @ rows.T
        return rows.conj() @ rows.T

    def pure_sld_qfim(self, states, derivatives):
        # Collapse the sample and state axes before forming the two Gram matrices.
        # The connection term is retained for each sample independently.
        psi, tangent = self.array(states), self.array(derivatives)
        n_params, batch, dim = tangent.shape
        overlaps = (tangent * psi.conj()).sum(axis=-1)
        gram = self.overlap_gram(tangent.reshape(n_params, batch * dim))
        connection = self.overlap_gram(overlaps)
        result = (4.0 / batch) * (gram - connection).real
        return self.host(0.5 * (result + result.T))

    def psd_power(self, matrix, power):
        eigenvalues, vectors = self.xp.linalg.eigh(hermitian(matrix))
        return self._spectral_power(eigenvalues, vectors, power)

    def _spectral_power(self, eigenvalues, vectors, power):
        mask = eigenvalues > 1e-12
        safe = self.xp.where(mask, eigenvalues, 1.0)
        if isinstance(power, complex):
            powered = self.xp.exp(power * self.xp.log(safe))
        else:
            powered = safe**power
        powered = self.xp.where(mask, powered, 0.0)
        return self.matmul(vectors * powered[..., None, :], adjoint(vectors))

    def polar(self, matrix):
        u, _, vh = self.xp.linalg.svd(matrix, full_matrices=False)
        return self.matmul(u, vh)

    def bures_barycenter(self, states, iters=8, reg=1e-6):
        eye = self.eye(states.shape[-1]) / states.shape[-1]
        center = hermitian((1.0 - reg) * states.mean(axis=0) + reg * eye)
        for _ in range(iters):
            values, vectors = self.xp.linalg.eigh(center)
            root = self._spectral_power(values, vectors, 0.5)
            inverse = self._spectral_power(values, vectors, -0.5)
            roots = self.psd_power(self.sandwich(root, states), 0.5)
            average = roots.mean(axis=0)
            center = hermitian(self.sandwich(inverse, self.matmul(average, average)))
            mass = trace(center).real
            center = center / self.xp.where(mass > 1e-12, mass, 1.0)
            center = hermitian((1.0 - reg) * center + reg * eye)
        return center

    def bures_distances(self, states, prototypes):
        root = self.psd_power(states, 0.5)
        inner = hermitian(self.sandwich(root[:, None], prototypes))
        eigenvalues = self.xp.linalg.eigvalsh(inner)
        tr_root = self.xp.sqrt(self.xp.clip(eigenvalues, 0.0, None)).sum(axis=-1)
        distances = trace(states).real[:, None] + trace(prototypes).real - 2.0 * tr_root
        return self.xp.clip(distances, 0.0, None)
