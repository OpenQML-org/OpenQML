"""Independent numerical fixtures for the channel and representation studies."""

from collections.abc import Sequence

import numpy as np

from openqml.quantumai import (
    AdaptiveMirroredPetzAndKLSeesaw,
    ContinualStudy,
    RecoveryStudy,
    TransferStudy,
)


def _hermitianize(x):
    return (x + x.swapaxes(-1, -2).conj()) / 2


def _build_4_tasks(
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Generate 4 jointly representable, non-trivial entangled quantum tasks in C^8.

    An unknown global Haar unitary U_world in SU(8) rotates 4 distinct 2D sectors:
    Task t classifies U_world |t> (class 0) vs U_world |t + 4> (class 1) under
    realistic coherent state dispersion. A single unitary U = U_world^H solves all
    4 tasks simultaneously, isolating true continual-learning forgetting vs plasticity.
    """
    h_raw = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    q_mat, r_mat = np.linalg.qr(h_raw)
    phases = np.diag(r_mat) / np.maximum(np.abs(np.diag(r_mat)), 1e-12)
    u_world = q_mat * phases

    tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for task in range(4):

        def _sample_split(n_per_class: int, task_index: int) -> tuple[np.ndarray, np.ndarray]:
            xs = []
            ys = []
            for cls in (0, 1):
                idx = task_index + 4 * cls
                base = u_world[:, idx]
                for _ in range(n_per_class):
                    noise = 0.16 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))
                    vec = base + noise
                    vec /= np.linalg.norm(vec)
                    xs.append(vec)
                    ys.append(cls)
            return np.array(xs, dtype=np.complex128), np.array(ys, dtype=int)

        x_tr, y_tr = _sample_split(12, task)
        x_te, y_te = _sample_split(10, task)
        tasks.append((x_tr, y_tr, x_te, y_te))
    return tasks


def _sample_subspace_states(
    rng: np.random.Generator,
    d_total: int,
    d_sig: int,
    class_protos: Sequence[np.ndarray],
    n_per_class: int,
    nuisance_weight: float = 0.80,
    sig_jitter: float = 0.10,
) -> tuple[list[np.ndarray], np.ndarray]:
    states: list[np.ndarray] = []
    labels: list[int] = []
    d_nuis = d_total - d_sig
    for c_idx, proto in enumerate(class_protos):
        for _ in range(n_per_class):
            z_s = rng.standard_normal(d_sig) + 1j * rng.standard_normal(d_sig)
            psi_s = proto + sig_jitter * z_s
            psi_s /= np.linalg.norm(psi_s)
            rho_s = np.outer(psi_s, psi_s.conj())

            z_n = rng.standard_normal(d_nuis) + 1j * rng.standard_normal(d_nuis)
            z_n /= np.linalg.norm(z_n)
            rho_n = np.outer(z_n, z_n.conj())

            rho = np.zeros((d_total, d_total), dtype=np.complex128)
            rho[:d_sig, :d_sig] = (1.0 - nuisance_weight) * rho_s
            rho[d_sig:, d_sig:] = nuisance_weight * rho_n
            states.append(_hermitianize(rho))
            labels.append(c_idx)
    return states, np.array(labels, dtype=int)


def closedloop_studies():
    rng = np.random.default_rng(21)
    sigma = np.diag([0.55, 0.25, 0.12, 0.08])
    vectors = np.stack([rng.standard_normal(4) + 1j * rng.standard_normal(4) for _ in range(24)])
    vectors = vectors @ np.sqrt(sigma)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    n_fock = 11
    v0 = np.zeros((n_fock, 2))
    v0[[0, 4], 0] = 1 / np.sqrt(2)
    v0[2, 1] = 1
    u, _, vh = np.linalg.svd(
        v0 + 0.18 * (rng.standard_normal((n_fock, 2)) + 1j * rng.standard_normal((n_fock, 2))),
        full_matrices=False,
    )
    recovery = RecoveryStudy(
        sigma,
        np.stack(AdaptiveMirroredPetzAndKLSeesaw.build_biased_2qubit_channel(0.25, 0.15)),
        vectors,
        np.linspace(-2, 2, 25),
        18,
        u @ vh,
        np.stack(
            AdaptiveMirroredPetzAndKLSeesaw.build_bosonic_photon_loss(11, 0.015, loss_events=3)
        ),
        3,
        (20.0, 12.0, 8.0),
        12,
        14,
        5,
        10,
    )
    rng = np.random.default_rng(21)
    tasks = _build_4_tasks(rng)
    continual = ContinualStudy(
        tasks,
        rng.normal(0, 0.12, size=99),
        65,
        0.2,
        0.985,
        0.55,
        0.25,
        0.45,
        0.28,
        0.85,
        1.60,
        12,
        4,
    )
    rng = np.random.default_rng(21)
    d_total, d_sig = 12, 4
    h_mix = rng.standard_normal((d_total, d_total)) + 1j * rng.standard_normal((d_total, d_total))
    u_mix = np.linalg.qr(h_mix)[0]

    def _rotate(states):
        return _hermitianize(u_mix @ np.stack(states) @ u_mix.conj().T)

    pre_protos = [np.eye(d_sig, dtype=np.complex128)[i] for i in range(d_sig)]
    n_pairs = 120
    pos_a: list[np.ndarray] = []
    pos_b: list[np.ndarray] = []
    for i in range(n_pairs):
        p_vec = pre_protos[i % d_sig]
        s_a, _ = _sample_subspace_states(
            rng, d_total, d_sig, [p_vec], 1, nuisance_weight=0.80, sig_jitter=0.08
        )
        s_b, _ = _sample_subspace_states(
            rng, d_total, d_sig, [p_vec], 1, nuisance_weight=0.80, sig_jitter=0.08
        )
        pos_a.append(s_a[0])
        pos_b.append(s_b[0])

    pos_a_rot, pos_b_rot = _rotate(pos_a), _rotate(pos_b)
    h4 = (
        np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=np.complex128,
        )
        / 2.0
    )
    ood_protos = [h4[i] for i in range(4)]

    ood_tr_raw, ood_y_tr = _sample_subspace_states(
        rng, d_total, d_sig, ood_protos, n_per_class=2, nuisance_weight=0.82, sig_jitter=0.10
    )
    ood_te_raw, ood_y_te = _sample_subspace_states(
        rng, d_total, d_sig, ood_protos, n_per_class=25, nuisance_weight=0.82, sig_jitter=0.10
    )
    ood_tr = _rotate(ood_tr_raw)
    ood_te = _rotate(ood_te_raw)

    d_al = 4
    u_al, _ = np.linalg.qr(
        rng.standard_normal((d_al, d_al)) + 1j * rng.standard_normal((d_al, d_al))
    )
    al_protos = [u_al[:, i] for i in range(4)]

    pool_states: list[np.ndarray] = []
    pool_labels: list[int] = []
    counts = (60, 12, 12, 12)
    for c_idx, cnt in enumerate(counts):
        for _ in range(cnt):
            jit = 0.24 if c_idx == 0 else 0.16
            psi = al_protos[c_idx] + jit * (
                rng.standard_normal(d_al) + 1j * rng.standard_normal(d_al)
            )
            psi /= np.linalg.norm(psi)
            p_mix = 0.18 if c_idx == 0 else 0.08
            rho = (1.0 - p_mix) * np.outer(psi, psi.conj()) + p_mix * np.eye(d_al) / d_al
            pool_states.append(_hermitianize(rho))
            pool_labels.append(c_idx)
    pool_labels_arr = np.array(pool_labels, dtype=int)

    al_test_states: list[np.ndarray] = []
    al_test_labels: list[int] = []
    for c_idx in range(4):
        for _ in range(30):
            psi = al_protos[c_idx] + 0.22 * (
                rng.standard_normal(d_al) + 1j * rng.standard_normal(d_al)
            )
            psi /= np.linalg.norm(psi)
            rho = 0.90 * np.outer(psi, psi.conj()) + 0.10 * np.eye(d_al) / d_al
            al_test_states.append(_hermitianize(rho))
            al_test_labels.append(c_idx)
    al_test_labels_arr = np.array(al_test_labels, dtype=int)

    h_probe = u_al @ np.diag([1.5, 0.5, -0.5, -1.5]).astype(np.complex128) @ u_al.conj().T

    seed_idx = [0, 60]
    budget = 5  # Low-budget active learning regime

    transfer = TransferStudy(
        pos_a_rot,
        pos_b_rot,
        d_sig,
        ood_tr,
        ood_y_tr,
        ood_te,
        ood_y_te,
        np.stack(pool_states),
        pool_labels_arr,
        np.stack(al_test_states),
        al_test_labels_arr,
        h_probe,
        seed_idx,
        budget,
        0.05,
        0.85,
        tuple(range(100, 108)),
    )
    return dict(recovery=recovery, continual=continual, transfer=transfer)


def write_studies(path):
    from dataclasses import asdict

    data = {}
    for study in closedloop_studies().values():
        fields = asdict(study)
        if "tasks" in fields:
            tasks = fields.pop("tasks")
            fields["task_count"] = len(tasks)
            for i, task in enumerate(tasks):
                for name, array in zip(("train", "labels", "test", "targets"), task, strict=True):
                    fields[f"task_{i}_{name}"] = array
        data.update(fields)
    np.savez(path, **data)
