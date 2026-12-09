# 快速上手

`openqml.quickstart` 提供与 PyTorch、scikit-learn 风格接口兼容的混合层与辅助函数，可直接接入现有模型和量化流程。

## 1. 按维度与延迟预算选择配置

```python
from openqml.quickstart import suggest_config

cfg = suggest_config(in_features=16, out_features=16, latency_budget_ms=8.0)
print(cfg)  # 返回 capacity ("small" / "medium" / "expressive") 与预估延迟
```

## 2. 在 `nn.Sequential` 中使用混合层

```python
import torch.nn as nn
from openqml.quickstart import QuantumResidualBlock

model = nn.Sequential(
    nn.Linear(16, 16),
    QuantumResidualBlock(16, 16, capacity="medium", seed=42),
    nn.Linear(16, 2),
)
```

- `QuantumResidualBlock` 保持 `in_features -> out_features` 形状不变，支持 `Adam` / `AdamW` 反向传播。
- 不需要残差分支时，可改用 `QuantumLinear(16, 16, capacity="small")`。

## 3. 替换已有 `nn.Module` 中的线性层

```python
import torch
from openqml.quickstart import embed_quantum_layer

# 默认定位倒数第二个 nn.Linear，也可通过 target_layer="fc2" 指定层名
model = embed_quantum_layer(existing_mlp, capacity="medium", residual=True)

opt = torch.optim.Adam(model.parameters(), lr=1e-2)
```

`embed_quantum_layer` 原地替换目标 `nn.Linear` 并保留原权重作为残差基线，无需修改训练循环。

## 4. 运行基线对比

```python
from openqml.quickstart import quick_benchmark

for task in ("classification", "regression", "portfolio"):
    print(quick_benchmark(task, seed=42))
```

## 5. 表格分类与组合优化示例

### 表格分类（`fit` / `predict` / `score`）

```python
import openqml as oq

clf = oq.QuantumClassifier(in_features=3, n_classes=2, capacity="small", epochs=25, lr=0.08, seed=42)
clf.fit(x_train, y_train)
acc = clf.score(x_test, y_test)
```

### 基数约束组合优化（WS-CVaR-QAOA）

```python
import numpy as np
from openqml.finance.quantum import CardinalityProblem
from openqml.finance.quantum_portfolio import WarmStartCVaRQAOAPlan

mu, cov = returns.mean(axis=0), np.cov(returns, rowvar=False)
prob = CardinalityProblem(matrix=0.5 * cov, linear=-mu, cardinality=2)
res = WarmStartCVaRQAOAPlan(prob, depth=1).solve(max_evals=16)
weights = np.asarray(res.best_bitstring, dtype=float)
weights /= weights.sum()
```

### 运行完整示例脚本

```sh
PYTHONPATH=src python3 examples/ten_minute_quickstart.py
```
