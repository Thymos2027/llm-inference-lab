# Ascend C 算子开发练习

在华为 HiDevLab 上练习 Ascend C 算子的编译、NPU 正确性验证和性能分析。主线从 Vector Add 的数据搬运与 Tiling 入手，最后交付 Fused Add + RMSNorm 的正确性和性能报告，以及一页 xLLM `block_table` 地址翻译任务评估。每周预计 6–9 小时，具体实验、验收和参考资料见[四周学习计划](LEARNING_PLAN.md)。

| 实验 | 内容 | 进度 |
| --- | --- | --- |
| 00 | [HiDevLab 环境与 Vector Add 验证](00-environment/README.md) | A2 vNPU 上编译、运行和正确性校验通过 |
| 01–04 | AI Core、存储层级、Vector Add、多核 Tiling、双缓冲 | 下一步做 Lab 01 |
| 05–08 | ReduceSum、Softmax、RMSNorm、算子级 Profiling | Vector Add 已试采一次，L2 cache evict 数据缺失。RMSNorm 待实现 |
| 09–10 | GEMV / Matmul、INT8 量化与反量化 | 待开始 |
| 11–12 | KV Cache Slot Mapping、MoE Token Routing | 待开始 |

现用环境为 HiDevLab Atlas A2 vNPU、Ubuntu 22.04.5 和 CANN 9.2.2，编译目标为 `dav-2201`。在远端 `/workspace` 编译和运行，版本与复现命令见 Lab 00。开始一个实验时再添加对应的编号目录，逐步记录源码、参考实现、验证结果和计时方法。
