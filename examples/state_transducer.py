"""Train a shared quantum state on UTF-8 JSON Lines and measure new strings."""

import argparse
import json
from pathlib import Path

from openqml import QuantumStateTransducer, QuantumTransducerConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Use one input/target object per line")
    fit.add_argument("pairs", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--bond-dim", type=int, required=True)
    fit.add_argument(
        "--trace-preserving",
        action="store_true",
        help="Train a memory channel without postselection",
    )
    fit.add_argument("--iterations", type=int, required=True)
    fit.add_argument("--symbols", default="", help="Optional group of interchangeable characters")
    fit.add_argument("--symbol-slots", type=int, default=1)
    measure = commands.add_parser("measure")
    measure.add_argument("checkpoint", type=Path)
    measure.add_argument("query")
    for command in (fit, measure):
        command.add_argument("--memory-mb", type=float)
        command.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "train":
        inputs, targets = [], []
        with args.pairs.open(encoding="utf-8") as lines:
            for i, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    inputs.append(row["input"])
                    targets.append(row["target"])
                except (ValueError, KeyError, TypeError) as error:
                    parser.error(f"Invalid training record on line {i} ({error})")
        config = QuantumTransducerConfig(
            bond_dim=args.bond_dim,
            trace_preserving=args.trace_preserving,
            seed=args.seed,
            max_memory_mb=args.memory_mb,
            exchangeable_symbols=args.symbols,
            symbol_slots=args.symbol_slots,
        )
        model = QuantumStateTransducer(config)
        report = model.fit(inputs, targets, iterations=args.iterations)
        path = model.save_quantum_weights(args.checkpoint)
        print(
            json.dumps(
                {
                    "checkpoint": str(path),
                    "loss": report.loss_history[-1],
                    "iterations": report.iterations,
                    "converged": report.converged,
                }
            )
        )
    else:
        model = QuantumStateTransducer.load_quantum_weights(
            args.checkpoint, max_memory_mb=args.memory_mb
        )
        print(model.generate(args.query, seed=args.seed))


if __name__ == "__main__":
    main()
