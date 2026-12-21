"""Synthetic labels from disjoint alphabets and paths from graph composition."""

import numpy as np

from openqml.quantum_ai import RelationStudyData, TextStudyData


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


def closedloop():
    groups = _words(22, 3)
    training = [(t, k) for k, g in enumerate(groups) for t in g]
    a, b = groups[0][0], groups[1][0]
    return TextStudyData(
        training, [(t + "s", k) for t, k in training], [(a + " " + b, b + " " + a)]
    )
