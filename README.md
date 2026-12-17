# OpenQML

[English](https://github.com/OpenQML-org/OpenQML/blob/main/docs/README.en.md) · [使用指南](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [PyPI](https://pypi.org/project/openqml/) · [官网](https://openqml.org/)

OpenQML（Open Quantum Machine Learning）是一个面向量子计算与机器学习的开源 Python 库，研究原生量子 AI、量子-经典混合 AI、量子-经典混合金融量化和跨框架量子编程。我们的目标是让量子计算成为开发者可以直接使用的一种计算资源：处理数据和训练模型时，可以沿用熟悉的数组、张量和训练接口；需要研究量子程序时，也可以深入电路、量子态和测量层。

OpenQML is an open-source Python library for native quantum AI research, hybrid machine learning, quantitative finance and cross-framework quantum programming.

## 核心功能

### 量子AI

我们正在设计一种不同与传统AI的Transformer和自回归架构的原生量子AI模型。研究从信息在量子态中的表示、量子信道中的演化和测量读出出发，探索学习、记忆和推断能否通过不同于经典注意力及逐词生成的方式实现。

目前，`openqml.quantum_ai` 提供字符量子态编码、量子态分类、Born 规则测量、Petz 信道恢复、基于量子 Fisher 信息的持续学习、少样本迁移和关联记忆组件。HQ-QID v21 将这些方向组织为四项模拟研究；其中复数矩阵乘积和状态重叠等操作可使用 OpenQML 自研 C99 CPU 内核或可选 Triton CUDA 内核。研究组件也可以与 OpenQML 的电路、密度矩阵和跨框架转换接口结合使用。

这是一条正在开发的研究路线，并非已经完成的通用量子语言模型；现阶段的结果来自特定规模和任务的经典硬件模拟。

[量子 AI 技术与使用指南](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

### 量子-经典混合AI

在现有的 PyTorch、JAX 和 Flax 模型中引入可训练的计算模块，沿用原框架的张量、损失函数和优化器。对于表格数据，可以直接使用 NumPy 分类器、回归器和特征映射；对于图像、序列和图数据，可以通过 `HybridArchitecture` 构建卷积、注意力、图网络和具有状态记忆的模型。

从高层接口到参数化量子电路、可微分读出和量子几何优化，OpenQML 将模型结构与计算后端分开，使开发者能够根据任务、精度和资源要求选择执行方式。是否适合采用量子计算取决于具体任务和执行条件。

[模型与估计器](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [深度学习](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [训练与自动微分](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [状态模型与生成模型](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

### 量子-经典混合金融量化

针对资产配置、风险度量和衍生品定价中的优化与概率估计问题，将经典统计和优化方法与适合特定任务的量子算法相结合。

`QuantPortfolioOptimizer` 接收收益率序列，支持持仓约束、换手惩罚、考虑交易成本与滑点的滚动回测；对于固定资产数量的配置问题，提供包括 QAOA 在内的求解路径。`QuantRiskEstimator` 提供 VaR 与 CVaR 估计，有限情景分布上的风险和有界收益定价可使用迭代量子振幅估计。结果中会记录所用方法或执行路径，便于理解模型输出与适用边界。

[资产配置、风险和定价](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

### 量子编程跨框架互操作

通过统一的中间表示（IR）连接 Qiskit、PennyLane、Cirq 和 OpenQASM。对受支持的量子门、符号参数、测量、经典控制和噪声信道进行导入与导出，而不必分别维护每对框架之间的转换逻辑。

`convert` 用于单次转换，`plan_conversion` 可在重复参数绑定时复用转换计划；`diagnose` 和 `interop_capabilities` 提供兼容性信息。转换受到目标框架的表达能力约束，遇到无法保留的语义时应查看诊断，而不是假定所有量子程序均可无损互转。

[跨框架编程指南](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## 自研计算底座

四个方向共享 OpenQML 的计算与执行系统，包括状态矢量、密度矩阵、采样、期望值、稀疏 Pauli 读出、张量网络执行和自动微分。原生 CPU 扩展、可选 CUDA 路径与便携 NumPy 实现服务于不同硬件和任务。运行时根据电路结构、请求的输出和内存限制选择合适的执行方案；稠密量子态所需的存储随量子比特数指数增长，局部读出及低纠缠结构则可利用更紧凑的计算表示。

[运行时与模拟器](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) · [共享计算内核](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [量子几何](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md)

## 安装

需要 Python 3.10 或更高版本。标准安装包含 NumPy、SciPy 及 CPU/便携执行所需的基础依赖，不要求预先安装量子 SDK 或机器学习框架。

```bash
python -m pip install -U openqml
```

```python
import openqml as oq
```

| 使用场景 | 安装方式 |
| --- | --- |
| PyTorch、JAX 或 Flax | `python -m pip install "openqml[torch]"`，或选择 `jax`、`flax` |
| Qiskit、PennyLane、Cirq | `python -m pip install "openqml[qiskit]"`，或选择 `pennylane`、`cirq` |
| OpenQASM 解析与 SDK 集成 | `python -m pip install "openqml[qasm]"` |
| Linux x86-64 上兼容的 NVIDIA CUDA 设备 | `python -m pip install "openqml[gpu]"` |
| 张量网络收缩路径优化 | `python -m pip install "openqml[compute]"` |

使用 `python -m openqml doctor --table` 检查 Python 环境与可用后端。

## 从哪里入手

| 任务 | Python 接口 | 文档 |
| --- | --- | --- |
| 量子态分类和编码 | `QuantumStateClassifier`、`CharacterQuantumEncoder` | [量子 AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md) |
| 原生量子 AI 模拟研究 | `QuantumOmegaClosedLoopV21` | [HQ-QID v21](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#hq-qid-v21) |
| 自定义神经网络层及混合模型 | `QuantumLinear`、`HybridArchitecture` | [模型](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) |
| 资产配置与尾部风险 | `QuantPortfolioOptimizer`、`QuantRiskEstimator` | [量化金融](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| 电路转换与执行 | `convert`、`plan_conversion`、`statevector`、`sample` | [互操作](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) · [运行时](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) |

[完整 Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [使用指南](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [示例代码](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
