"""Print the four HQ-QID simulation reports."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from openqml.quantumai import (
    ContinualStudy,
    QAMReadout,
    QuantumOmegaClosedLoop,
    RecoveryStudy,
    TextStudyData,
    TransferStudy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="UTF-8 JSON with training, evaluation, order_pairs and readout"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--states",
        required=True,
        type=Path,
        help="NPZ with recovery, continual training and transfer arrays",
    )
    args = parser.parse_args()
    with np.load(args.states, allow_pickle=False) as arrays:

        def study(cls):
            options = {}
            for field in fields(cls):
                if field.name == "tasks":
                    options["tasks"] = [
                        tuple(
                            arrays[f"task_{i}_{name}"]
                            for name in ("train", "labels", "test", "targets")
                        )
                        for i in range(int(arrays["task_count"]))
                    ]
                elif field.name in arrays:
                    value = arrays[field.name]
                    options[field.name] = value.item() if value.ndim == 0 else value
            return cls(**options)

        recovery = study(RecoveryStudy)
        continual = study(ContinualStudy)
        transfer = study(TransferStudy)
    raw = json.loads(args.data.read_text(encoding="utf-8"))
    readout = QAMReadout(**raw.pop("readout"))
    data = TextStudyData(**raw)
    report = QuantumOmegaClosedLoop().run_full_closedloop_benchmark(
        data,
        seed=args.seed,
        readout=readout,
        recovery=recovery,
        continual=continual,
        transfer=transfer,
    )

    print("Channel recovery")
    print(
        f"  Noisy, standard Petz, and projected fidelities: {report.blind_raw_fid:.6f}, "
        f"{report.blind_std_petz_fid:.6f}, {report.blind_polar_petz_fid:.6f}"
    )
    print(f"  Relative infidelity reduction: {report.polar_infidelity_reduction:.2%}")
    print(
        f"  Bosonic Knill–Laflamme residual: "
        f"{report.bosonic_kl_before:.6f} -> {report.bosonic_kl_after:.6f}"
    )
    print(
        f"  Bosonic entanglement fidelity: "
        f"{report.bosonic_f_ent_before:.6f} -> {report.bosonic_f_ent_after:.6f}"
    )
    print(
        f"  Stiefel and trace-preservation errors: "
        f"{report.bosonic_stiefel_err:.2e}, {report.bosonic_cptp_err:.2e}"
    )

    print("\nContinual learning on the supplied SU(8) tasks")
    regimes = (
        ("Sequential", report.su8_naive_acc, report.su8_naive_bwt),
        ("Diagonal QEWC", report.su8_diag_qewc_acc, report.su8_diag_qewc_bwt),
        ("Full QFIM QEWC", report.su8_full_qewc_acc, report.su8_full_qewc_bwt),
        (
            "Spectral projection and replay",
            report.su8_hybrid_qfish_acc,
            report.su8_hybrid_qfish_bwt,
        ),
    )
    for name, accuracy, backward_transfer in regimes:
        print(f"  {name}: {accuracy:.2%} accuracy, {backward_transfer:+.2%} backward transfer")

    print("\nFew-shot transfer and active labeling")
    print(
        f"  Transfer accuracy: {report.ssl_ood_scratch_acc:.2%} -> "
        f"{report.ssl_ood_pretrained_acc:.2%} ({report.ssl_ood_transfer_gain * 100:+.2f} pp)"
    )
    print(
        f"  Accuracy after {transfer.query_budget} queries (active, random): "
        f"{report.active_final_acc:.2%}, {report.random_final_acc:.2%}"
    )
    print(
        f"  Queries to reach {transfer.target_accuracy:.0%} accuracy (active, random): "
        f"{report.active_queries_to_target:g}, {report.random_queries_to_target:g}"
    )

    print("\nAssociative memory and subword readout")
    print(
        f"  Noisy readout accuracy: {report.qam_raw_noisy_acc:.2%} "
        f"(fidelity {report.qam_raw_fid:.4f})"
    )
    print(
        f"  Recovered readout accuracy: {report.qam_denoised_acc:.2%} "
        f"(fidelity {report.qam_denoised_fid:.4f})"
    )
    print(
        f"  Out-of-vocabulary accuracy: {report.subword_oov_acc:.2%} "
        f"(token-order distance {report.subword_order_dist:.4f})"
    )


if __name__ == "__main__":
    main()
