# 系统设计

`main.py` 根据命令行选择运行模式，完成配置合并、确定随机种子和设备，并创建独立结果目录。Step 1 检查由 `src/utils/verification.py` 调用数据、模型及存储模块。配置集中存放于 `configs`，应用层负责把各段配置传给对应模块。

## 数据与模型

`load_mnist` 返回官方训练集和测试集。 `split_dataset` 通过独立的随机数生成器生成互斥的训练及验证子集，固定种子使集中式和联邦流程可以共享相同索引。 `create_dataloader` 为每个加载器设置独立的种子，`inspect_dataset` 从标签张量计算类别计数。

`build_model` 创建 `MNISTMLP`。默认层宽为 784 → 200 → 200 → 10，隐藏层使用 ReLU。模型输出 logits，可直接传给交叉熵。模型工厂可为客户端分别创建结构一致的模型。

## 后续接口

| 模块 | 接口 | 契约 |
| --- | --- | --- |
| `data.partition` | `partition_iid`、`partition_non_iid`、`partition_dataset`、`validate_partition` | 返回客户端 ID 到训练子集局部索引的映射，要求非空、互斥及完整覆盖 |
| `training.trainer` | `build_optimizer`、`train_one_epoch`、`train_epochs` | 集中式和客户端复用单模型训练逻辑 |
| `evaluation.evaluator` | `evaluate` | 在评估模式下关闭梯度，按样本计算平均损失及准确率 |
| `federated.client` | `FederatedClient` | 接收全局状态，使用独立本地模型和优化器，返回 `ClientUpdate` |
| `federated.server` | `FederatedServer` | 选客户端，收集更新，管理并评估全局模型 |
| `federated.aggregation` | `fedavg` | 检查参与更新与模型状态，按本地样本数加权并返回独立状态 |
| `federated.coordinator` | `initialize_clients`、`run_round`、`run_federated_training` | 依次调度选取、广播、本地更新、聚合和验证，用 `RoundResult` 记录结果 |

客户端只访问分配给自己的训练子集。客户端模型状态交换使用独立张量快照。每个轮次的本地指标与全局验证指标使用独立字段。官方测试集用于最终评估。
