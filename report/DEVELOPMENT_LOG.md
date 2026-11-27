# 开发记录

## 2026-11-27 · Step 1 V1

- 初始化 Windows 本地 Git 和独立虚拟环境。使用 Python 3.13.7、PyTorch 2.15.0+cpu 和 Torchvision 0.29.2+cpu。
- 下载并读取官方 MNIST，验证默认数据划分、199,210 参数的 MLP、真实批次前向传播和权重回读，19 项测试通过。
- 首轮子进程测试遇到 Windows 沙箱临时路径过长，改用项目下的短路径后通过。历史检查结果存于 `results/development/`。

## 2026-11-27 · Step 1 V2

### 目标与变更

- 将配置、数据及模型扁平化至 `config.py`、`src/dataset.py` 和 `src/model.py`。 `main.py` 的默认入口完成整套 Step 1 验证，测试合并到 `tests/test_core.py`。
- 移除 YAML、Pandas 依赖声明，以及旧配置、占位模块和重复文档。复用现有 `.venv`，将 MNIST 缓存迁到 `data/MNIST/`。
- 用真实 MNIST 批次执行 MLP 前向传播和交叉熵，回读模型参数后删除本次检查的临时文件。

### 验证

- PowerShell 从父目录直接启动 `main.py` 成功。默认检查读取了 54,000 张训练图、6,000 张验证图和 10,000 张测试图，输出形状为 `[64, 10]`，交叉熵为有限值，回读参数与原参数逐项一致。
- `--device cpu --no-download --batch-size 16 --seed 7` 通过离线检查，输出形状为 `[16, 10]`。
- `pip check` 通过，五项声明依赖均可导入。`pytest -v` 通过全部 22 项测试，包含真实 MNIST 数据测试。
- 实际验证使用 Python 3.13.7 和 PyTorch 2.15.0+cpu。PyCharm 图形界面的 Run 操作待验证。

### 下一阶段

实现共享训练与评估函数，以及集中式学习基线。
