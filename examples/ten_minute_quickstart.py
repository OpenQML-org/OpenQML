"""Fit a classifier and factor signal on a user-supplied chronological split."""

import argparse

import numpy as np

from openqml import QuantAlphaSignal, QuantumClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="NPZ with features, labels and forward_returns")
    parser.add_argument("--split", required=True, type=int, help="Number of training rows")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as batch:
        features, labels, returns = (batch[k] for k in ("features", "labels", "forward_returns"))
    cut = args.split
    if features.ndim != 2 or labels.shape != (len(features),) or returns.shape != labels.shape:
        parser.error("Provide a feature matrix with a label and a forward return for each row.")
    if not 0 < cut < len(features) - 1:
        parser.error("Reserve training rows and at least two evaluation rows.")
    settings = dict(epochs=args.epochs, lr=args.lr, seed=args.seed)
    clf = QuantumClassifier(**settings).fit(features[:cut], labels[:cut])
    signal = QuantAlphaSignal(**settings).fit(features[:cut], returns[:cut])
    print("QuantumClassifier test accuracy", clf.score(features[cut:], labels[cut:]))
    print(
        "QuantAlphaSignal out-of-sample IC",
        signal.information_coefficient(features[cut:], returns[cut:]),
    )


if __name__ == "__main__":
    main()
