"""Print the four HQ-QID v21 simulation reports."""

from openqml.quantum_ai import QuantumOmegaClosedLoopV21


def main() -> None:
    report = QuantumOmegaClosedLoopV21().run_full_closedloop_benchmark(seed=21)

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

    print("\nContinual learning on four SU(8) tasks")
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
        f"  Accuracy after five queries (active, random): "
        f"{report.active_final_acc:.2%}, {report.random_final_acc:.2%}"
    )
    print(
        f"  Queries to reach 85% accuracy (active, random): "
        f"{report.active_queries_to_85:g}, {report.random_queries_to_85:g}"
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
