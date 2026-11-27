# JC4001 · Federated Learning on MNIST

V2.0 Step 1 是单机联邦学习模拟的基础框架。运行入口读取 MNIST，按固定种子划分训练集与验证集，并检查 MLP 的前向传播、交叉熵和权重回读。

## 安装

在项目目录打开 PowerShell。指引推荐 Python 3.11，本地验证使用 Python 3.13.7。已有 `.venv` 时可直接使用现有解释器。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

该命令安装 CPU 版 PyTorch。使用 CUDA 时可按 PyTorch 官方安装说明选择对应构建。PyCharm 中选择 `.venv\Scripts\python.exe` 作为项目解释器，然后运行 `main.py`。

## 运行和测试

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --device cpu --no-download
.\.venv\Scripts\python.exe -m pytest -v
```

`main.py` 默认执行 `check`。首次运行时会在 `data/MNIST/` 缓存数据，后续可用 `--no-download` 离线检查。可用 `--seed`、`--device`、`--batch-size`、`--data-dir` 和 `--results-dir` 覆盖本次检查的配置。相对数据和结果路径以项目目录为基准。

默认使用 54,000 张训练图、6,000 张验证图和 10,000 张官方测试图。检查会输出实际运行结果，并用临时检查点验证参数回读。首次下载完成后，pytest 会同时验证真实 MNIST。

## 目录与后续阶段

| 路径 | 用途 |
| --- | --- |
| `config.py` | 路径和实验默认参数 |
| `main.py` | 环境、数据与模型检查 |
| `src/dataset.py` | MNIST 预处理、拆分、统计和 DataLoader |
| `src/model.py` | 199,210 参数的 MNIST 2NN |
| `tests/test_core.py` | 配置、数据、模型和入口测试 |
| `experiments/` | 后续统一实验脚本目录 |
| `results/metrics/`、`results/figures/`、`results/models/` | 后续 CSV、图表和模型输出 |
| `report/DEVELOPMENT_LOG.md` | 开发与验证记录 |

`centralized`、`federated`、`experiment` 为后续模式，目前会明确提示阶段状态。下一阶段接入集中式基线，再实现 IID / Non-IID 客户端划分和 FedAvg。
