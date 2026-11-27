# 实验指南

当前可用命令和有效配置的生成方式见 [README](../README.md)。正式实验模式在后续阶段接入。

| 实验 | 配置 | 变量 |
| --- | --- | --- |
| EXP-01 | `centralized.yaml` | 集中式基线 |
| EXP-02 | `exp_client_number.yaml` | IID，5 个客户端 |
| EXP-03 | `federated_iid.yaml` | IID，10 个客户端 |
| EXP-04 | `exp_client_number.yaml` | IID，20 个客户端 |
| EXP-05 | `federated_non_iid.yaml` | Non-IID，10 个客户端 |

客户端数量实验预留 `--num-clients` 覆盖项。比较不同方法时应固定训练验证拆分、模型结构及可控的训练参数。正式训练接入后按 epoch 或轮次记录训练损失、验证损失、准确率与耗时，并保存实验的有效配置。
