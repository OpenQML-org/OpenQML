"""Train a hybrid regressor on user-provided features and targets."""

import argparse

import numpy as np

from openqml import QuantumLinear, QuantumRegressor, QuantumResidualBlock


def train(x, y, *, epochs, lr, seed):
    try:
        import torch
        from torch import nn
    except ImportError:
        return QuantumRegressor(epochs=epochs, lr=lr, seed=seed).fit(x, y).predict(x)

    width = x.shape[1]
    targets = torch.as_tensor(y, dtype=torch.float32).reshape(len(x), -1)
    features = torch.as_tensor(x, dtype=targets.dtype)
    block = QuantumResidualBlock(width, seed=seed)
    head = QuantumLinear(width, targets.shape[1], seed=seed)
    model = nn.Sequential(block.to_torch(), head.to_torch()).to(dtype=targets.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(features), targets)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(features).cpu().numpy().reshape(y.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="NPZ with features and forward_returns")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        x, y = data["features"], data["forward_returns"]
    if x.ndim != 2 or y.shape != (len(x),) or args.epochs < 1 or not 0 < args.lr < np.inf:
        parser.error(
            "Provide aligned rows, a positive epoch count and a finite positive step size."
        )
    pred = train(x, y, epochs=args.epochs, lr=args.lr, seed=args.seed)
    print("Training MSE", np.mean((pred.reshape(y.shape) - y) ** 2))


if __name__ == "__main__":
    main()
