# 开发日志

## 2026-11-27 · Step 1

- 在 Windows 项目目录初始化本地 Git 和独立 `.venv`。使用本机 Python 3.13.7，安装 PyTorch 2.15.0+cpu、Torchvision 0.29.2+cpu 及其余项目依赖。`pip check` 通过。
- Torchvision 下载并读取了官方 MNIST。种子 42 的训练、验证和测试集分别为 54,000、6,000 和 10,000 张。单图维度为 `[1, 28, 28]`，默认批次为 `[64, 1, 28, 28]`。
- 默认 MLP 含 199,210 个参数，真实 MNIST 批次的模型输出为 `[64, 10]`。Smoke Test 验证交叉熵为有限数值，检查点重新加载后的参数逐项一致。
- 四种检查模式均在 PowerShell 通过。PyCharm 图形界面的 Run 操作待验证。
- 首轮 pytest 的两个子进程测试遇到 Windows 沙箱临时目录路径过长。将 CLI 测试的临时目录改成项目下的短路径后，常规 `python -m pytest -v` 通过全部 19 项测试，包含真实 MNIST 的离线集成测试。
