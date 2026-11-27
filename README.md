# JC4001 Distributed Systems · Federated Learning on MNIST

Step 1 搭建单机 Client–Server 联邦学习项目的基础设施。当前可检查 Python 环境、读取真实 MNIST、验证 MLP 前向传播，并保存每次运行的有效配置、日志和检查结果。

## 环境安装

在项目根目录打开 PowerShell。规划推荐 Python 3.11，本地开发环境使用已安装的 Python 3.13。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

CPU 构建来自 [PyTorch 官方安装源](https://pytorch.org/get-started/locally/)。使用 CUDA 时，请先按该页面选取与你的平台和驱动匹配的 PyTorch 构建。PyCharm 中选择项目的 `.venv\Scripts\python.exe` 为解释器，再运行 `main.py` 即可执行默认环境检查。

## 运行检查

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --mode inspect-data
.\.venv\Scripts\python.exe main.py --mode inspect-model
.\.venv\Scripts\python.exe main.py --mode smoke-test --device cpu
.\.venv\Scripts\python.exe -m pytest -v
```

首次执行数据检查或 Smoke Test 时，Torchvision 会下载 MNIST 到 `data/raw`。数据缓存就绪后可加 `--no-download` 离线运行。默认按种子 42 将官方训练集拆为 54,000 张训练图和 6,000 张验证图，另使用 10,000 张官方测试图。实际 MNIST 集成测试在缓存就绪时运行。

配置由 `configs/default.yaml`、`--config` 指定的实验配置和命令行覆盖项依次合并。数据及结果目录的相对路径以项目根目录为准，`--config` 的相对路径以命令运行目录为准。

```powershell
.\.venv\Scripts\python.exe main.py --mode inspect-model --config configs/federated_iid.yaml --seed 7 --device cpu
```

每次检查生成独立的 `results/development/<run_id>/`，其中包含运行元数据、有效配置、日志和检查结果。Smoke Test 还会按配置保存用于回读校验的临时开发模型权重。

## 模块与进度

- `src/data` 负责数据加载、训练验证拆分及标签统计。
- `src/models` 提供共享 MNIST 2NN，默认模型含 199,210 个参数。
- `src/utils` 管理配置、设备、随机种子、存储和检查。
- `src/training`、`src/federated`、`src/evaluation` 和 `experiments` 提供后续阶段的接口。集中式训练、客户端划分与训练、FedAvg、通信及正式实验均标记为 TODO。

详见 [系统设计](docs/SYSTEM_DESIGN.md)、[开发计划](docs/DEVELOPMENT_PLAN.md) 和 [实验指南](docs/EXPERIMENT_GUIDE.md)。
