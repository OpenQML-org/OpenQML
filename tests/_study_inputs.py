"""Synthetic labels from disjoint alphabets and paths from graph composition."""

import numpy as np

from openqml.quantumai import RelationStudyData, TextStudyData


def _words(seed, count=6):
    rng = np.random.default_rng(seed)
    return [["".join(map(chr, rng.integers(97, 123, 8))) for _ in range(count)] for _ in range(4)]


def classification():
    training, evaluation, probes, entailment = [], [], [], []
    groups = _words(100, 12)
    for label, words in enumerate(groups):
        training.extend((" ".join(words[i : i + 4]), label) for i in range(0, 12, 2))
        evaluation.extend((" ".join(words[i : i + 4][::-1]), label) for i in (0, 6))
        other = groups[(label + 1) % len(groups)]
        seq = words[2:6] + other[2:6]
        probes.append((" ".join(seq), " ".join(seq[::-1])))
        entailment.append((evaluation[-1][0], training[-3][0], " ".join(other[:4])))
    return TextStudyData(training, evaluation, probes, entailment)


def singularity():
    groups = _words(11)
    train, held, probes = [], [], []
    for label, g in enumerate(groups):
        for indices in ((0, 1, 2), (3, 0, 4), (5, 1, 4), (2, 4, 5)):
            train.append((" ".join(g[i] for i in indices), label))
        for i in range(2):
            held.append((" ".join((g[i], g[5 - i], g[i + 2] + "s")), label))
        other = groups[(label + 1) % len(groups)]
        seq = [*g[:2], g[2][::-1], *other[:2]]
        probes.append((" ".join(seq), " ".join(seq[::-1])))
    # Two parallel chains and a disjoint cycle.
    edges = [(base + i, i, base + i + 1) for base in (0, 4) for i in range(2)]
    edges += [(i, 2, i + 4) for i in range(3)] + [(3, 0, 7), (7, 1, 3)]
    corrupt = [(h, r, (t + 1) % 8) for h, r, t in edges]
    graph = {(h, r): t for h, r, t in edges}
    paths = [
        (h, (r, s), graph[t, s])
        for h, r, t in edges
        for s in range(3)
        if (t, s) in graph and graph[t, s] != h
    ]
    analogies = [
        (a, b, c, d)
        for a, r, b in edges
        for c, s, d in edges
        if r == s and a < c and a < 3 and c != 3 and c != 7
    ]
    return TextStudyData(train, held, probes), RelationStudyData(edges, corrupt, paths, analogies)


def closedloop_readout():
    from openqml.quantumai import QAMReadout

    return QAMReadout(0.72, 0.08, 0.14, 20, 3, 0.55, 0.55)


def closedloop():
    groups = _words(22, 3)
    training = [(t, k) for k, g in enumerate(groups) for t in g]
    a, b = groups[0][0], groups[1][0]
    return TextStudyData(
        training, [(t + "s", k) for t, k in training], [(a + " " + b, b + " " + a)]
    )


def optical_inputs(code, seed):
    return dict(
        code_isometry=code,
        alpha=1.5,
        duration=0.25,
        kappa_dt=0.06,
        p_phi=0.05,
        phase_angle=0.35,
        gqsp_angles=np.random.default_rng(seed).normal(scale=0.3, size=(3, 2)),
        initial_phase=0.0,
    )


def optical_code():
    from scipy.special import factorial

    n = np.arange(12)

    def coherent(alpha):
        return np.exp(-(abs(alpha) ** 2) / 2) * (alpha**n) / np.sqrt(factorial(n))

    p, m, ip, im = [coherent(z) for z in (1.5, -1.5, 1.5j, -1.5j)]
    return np.linalg.qr(np.column_stack([p + m, p - m, ip + im, ip - im]))[0]


def cooling():
    from openqml.quantumai import LindbladDissipativeCoolingQAM

    i = np.eye(2)
    x = i[::-1, :]
    y = 1j * np.diag([-1, 1]) @ x
    return LindbladDissipativeCoolingQAM(
        couplings=[np.kron(a, b) for a, b in ((x, i), (i, x), (x, x), (y, i))],
        tau=2.6,
        cooling_rounds=6,
        frequency_window=(-2.2, -0.25),
        beta=10.0,
    )


def context_probe(dim):
    from openqml.quantumai import ContextualProbe

    eye = np.eye(dim)
    p = np.outer(eye[0], eye[0])
    direction = (eye[0] + eye[-1]) / np.sqrt(2)
    q = np.outer(direction, direction)
    u = np.roll(eye, 1, axis=0)
    return ContextualProbe((p, q), eye[0], [(u, target) for target in np.roll(eye, -1, axis=0)])


def fisher_schedule():
    from openqml.quantumai import FisherSchedule

    return FisherSchedule(
        init_scale=0.25,
        rate=0.28,
        regularized_rate=0.14,
        natural_rate=0.24,
        diagonal_penalty=2.2,
        full_penalty=2.8,
        natural_penalty=2.0,
        null_threshold=0.28,
        protected_weight=8,
        full_weight=4,
        damping=0.06,
        gradient_bound=3.0,
        step_bound=1.5,
    )


def singularity_parameters(d):
    from scipy.linalg import expm

    from openqml.quantumai import LudersProbe, MagnusSettings
    from openqml.quantumai.quantum_singularity_autonomous import _random_su

    n = 6
    levels = np.arange(n)
    eye = np.eye(d)
    a = np.diag(np.sqrt(levels[1:]), 1)
    u = expm(-0.22j * (-0.35 * ((a.T @ a.T) @ (a @ a)) + 0.22 * (a.T @ a.T + a @ a)))
    eta = np.exp(-0.28)
    keep = np.diag(eta ** (levels / 2))
    jump = np.diag(np.sqrt(levels[1:] * (1 - eta) * eta ** levels[:-1]), 1)
    rest = np.diag(np.sqrt(np.maximum(0, 1 - np.diag(keep.T @ keep + jump.T @ jump))))
    prob = np.minimum(0.42, 0.14 * (levels + 0.8))
    prob[0] = 0.002
    phases = [
        np.kron(np.diag(np.sqrt(1 - prob)), eye),
        np.kron(np.diag(np.sqrt(prob)), np.diag((-1.0) ** np.arange(d))),
    ]
    ops = [phase @ np.kron(k @ u, eye) for k in (keep, jump, rest) for phase in phases]
    rng = np.random.default_rng(2037)
    angles = rng.normal(0, 0.15, (4, 3))
    setup = dict(
        code_isometry=np.kron(np.eye(n)[:, 2:3], eye),
        noise_operators=ops,
        gqsp_angles=angles,
        n_classes=d,
        recovery_steps=55,
        recovery_rate=3.2,
        outer_iters=65,
        inner_R=6,
        inner_V=6,
        eta_R=3.5,
        eta_V=3.5,
        quadrature_nodes=12,
        n_word_buckets=256,
        n_subword_buckets=128,
        magnus_gamma=0.65,
        settings=MagnusSettings(0.06, 0.15, 3, 2.8),
        basin_dim=3,
        gamma=0.88,
        seed=2026,
    )
    probes = [
        eye[0],
        eye[1],
        1j ** (np.arange(d) ** 2) / np.sqrt(d),
        (-1.0) ** np.arange(d) / np.sqrt(d),
    ]
    tasks = []
    for idx, second in enumerate((2, 1, 3)):
        unitary = _random_su(d, np.random.default_rng(101 * (idx + 1)))
        rng = np.random.default_rng(500 + idx)
        rows = []
        for label in (0, 1):
            for _ in range(4):
                vector = unitary @ (
                    eye[(label * second) % d]
                    + 0.14 * (rng.normal(size=d) + 1j * rng.normal(size=d))
                )
                vector /= np.linalg.norm(vector)
                rows.append((0.92 * np.outer(vector, vector.conj()) + 0.08 * eye / d, label))
        tasks.append(rows)
    beta = 1.5
    rho = 0.7 * np.outer(eye[0], eye[0]) + 0.3 * eye / d
    analysis = dict(
        context=LudersProbe(rho, eye[0], (eye[0] + eye[1]) / np.sqrt(2)),
        schedule=fisher_schedule(),
        dual_iterations=60,
        order_threshold=0.05,
        moment_decay=(0.85, 0.99),
        ssl_steps=55,
        ssl_rate=0.6,
        ssl_margin=0.55,
        negative_penalty=0.85,
        recovery_probes=probes,
        lr_enc=0.12,
        lr_gqsp=0.04,
        lr_povm=0.14,
        lie_decay=0.008,
        continual_tasks=tasks,
        task_steps=[48, 44, 44],
        noise_weight=0.46,
        leak=0.04,
        recall_steps=3,
        n_fock=12,
        beta=beta,
        evolution_time=2.5,
        loss_rate=0.004,
        noisy_amplitude=beta * np.exp(2j * np.pi / 3) * 0.48 + 0.45j,
    )
    return setup, analysis
