"""Run a two-qubit circuit and export it with the base OpenQML installation.

From the repository root, run python examples/ten_minute_quickstart.py.
"""

from __future__ import annotations

import openqml as oq


def main() -> None:
    circuit = oq.Circuit(2).h(0).cx(0, 1)
    state = oq.statevector(circuit, backend="numpy")
    print("Probabilities for 00, 01, 10, 11:", (abs(state) ** 2).round(3))

    angle = oq.Parameter("angle")
    rotation = oq.Circuit(1).ry(angle, 0)
    observable = oq.PauliString("Z")
    bindings = {"angle": 0.4}
    value = oq.expectation(rotation, observable, bindings)
    gradient = oq.adjoint_vjp(rotation, [observable], bindings, [[1.0]])[0, 0]
    print(f"Z expectation: {value:.6f}, derivative: {gradient:.6f}")

    print(oq.convert(circuit, target="openqasm3").value)


if __name__ == "__main__":
    main()
