# Ascend NPU 开发学习计划

参见[仓库总学习计划](../LEARNING_PLAN.md)和[Ascend C 实验入口](README.md)。

已有 [CUDA Naive SGEMM](../01-cuda-matmul/01-naive/README.md) 练习和两张 Ascend 910B4-1（64 GB/卡）的真实模型 vLLM-Ascend Profiling 经验。这次在华为 HiDevLab 云平台上做 Ascend C 算子开发、真机验证和性能测试。以实验环境实际分配的 NPU 为准，主线按单卡安排。每周安排约 6–9 小时，实验代码和原始数据放在现有 Inference Lab 的 `04-ascend-c/` 目录。

**四周最低验收**是能独立在真机跑通、验证和分析一个融合 RMSNorm 算子，并写出一页 xLLM `block_table` 地址翻译任务的技术评估。环境准备之后有 12 个实验，主线做完整，扩展项完成最小用例即可。遇到环境或精度问题，可以把完整算子阶段延至第 5 周。

## 当前进度

- [Lab 00](00-environment/README.md) 已在 HiDevLab A2 vNPU 上完成官方 Vector Add 的编译、运行与正确性校验。工作目录保留规则和可见的驱动、固件信息待补记。
- Lab 08 已完成 Vector Add 的一次算子级采集，L2 cache evict 数据缺失。RMSNorm 的采集留待算子完成后进行。
- 下一节是 Lab 01，先画 Vector Add 和 Matmul 的数据搬运路径。

## 实验路线

| 周次 | 实验 | 每周交付 |
| --- | --- | --- |
| 第 1 周 · Ascend C 基础 | Lab 00–04 | 一张硬件数据流图，带尾块处理的多核 Vector Add，单缓冲和双缓冲对比 |
| 第 2 周 · 归约与性能分析 | Lab 05–08 | ReduceSum、Softmax 小样例，RMSNorm 初版和一次算子级采样 |
| 第 3 周 · 完成一个大模型算子 | 收尾 Lab 07–08，推进 Lab 09–10 | Fused Add + RMSNorm 的正确性与性能报告，Matmul 和量化各一个小样例 |
| 第 4 周 · 推理应用与社区任务 | Lab 11–12 | Slot Mapping 的 Python 参考与 NPU 实现，MoE 重排参考样例，一页社区任务评估 |

## 第 1 周 · 硬件、数据搬运与流水线

- [ ] **Lab 00｜环境准备。** 打开 HiDevLab 分配的 Ascend 开发环境，在实验终端记录实际可见的 NPU 型号、SoC 名称、卡数、CANN Toolkit 和编译器版本。补记平台页面或终端可见的镜像、驱动和固件版本。从与该 CANN 版本及目标 SoC 匹配的官方样例开始，在云端 NPU 完成一次编译、执行和输出校验。确认工作目录的保留规则，并在 `04-ascend-c/` 记录官方源码版本、运行命令和验证结果。
- [ ] **Lab 01｜AI Core 与存储层级。** 理解 Vector、Cube、Scalar 的分工，画出 Vector Add 的 GM → UB → GM，以及常见 Matmul 的 GM → L1 → L0A/L0B → Cube → L0C → GM 路径。结合 MTE 理解搬运与计算为何有机会重叠。GM 与 CUDA Global Memory、Cube 与 Tensor Core 可用于功能类比。Ascend C 的任务编号和分核方式要按本平台编程模型理解。
- [ ] **Lab 02｜Vector Add。** 用 Kernel 直调写 FP16 Add，拆成 `CopyIn → Compute → CopyOut`。读懂 `GlobalTensor`、`LocalTensor`、`DataCopy`、`TPipe`、`TQue`、`TBuf`。用 CPU 参考值检查输出，梳理 `AllocTensor → EnQue → DeQue → FreeTensor` 的生命周期。
- [ ] **Lab 03｜多核与 Tiling。** 实现单核单 Tile、单核多 Tile、多核均匀切分、支持尾块的多核版本。用 `GetBlockIdx()` 和 `GetBlockNum()` 分派工作，记清 Host 计算的参数与 Kernel 消费的参数。至少测小输入、Tile 边界前后、长度无法整除核数和向量搬运对齐单位的情况。尾部搬运按目标型号与 API 的对齐、填充和边界规则实现。
- [ ] **Lab 04｜Double Buffer。** 比较 `BUFFER_NUM=1` 和 `BUFFER_NUM=2`。先固定核数、输入和 tile 大小看流水变化，再分别扫描 tile 大小看各自最佳配置。比较 Kernel 延迟、有效带宽和 UB 占用，并用多 Tile 输入解释预热、稳态和排空。

Tiling 手算用 65,536 个 FP16 元素、4 核、每核 4 个 Tile。每核负责 16,384 个元素，每 Tile 为 4,096 个元素。单份输入 Tile 为 8 KiB，两输入一输出的原始缓冲合计 24 KiB。三者都用双缓冲时，这部分增加到 48 KiB，实际还要计入对齐和临时空间。若三个流水阶段均为 1 个时间单位，4 个 Tile 串行耗时 12，理想三阶段流水耗时 6。用真实采样检查资源争用和同步对重叠的影响。

### Lab 00 · HiDevLab 实验终端检查

~~~bash
npu-smi info
ls -l /usr/local/Ascend/
ls -l /usr/local/Ascend/ascend-toolkit/
find /usr/local/Ascend -name version.info -print 2>/dev/null
command -v bisheng
command -v msprof
g++ --version
cmake --version
~~~

按 HiDevLab 实验终端实际可见的命令和目录执行以上检查。若 `npu-smi` 或宿主机信息在终端不可见，以平台页面提供的信息补记。实验环境已安装 `torch_npu` 时，补记版本和运行时可见的设备数。

~~~bash
python3 -c "import torch, torch_npu; print(torch.__version__); print(torch_npu.__version__); print(torch.npu.device_count())"
~~~

如果 Toolkit 已安装但命令不可见，按该版本安装文档加载对应的环境脚本后重试。根据 Lab 00 记录选用匹配版本的 API 和样例。硬件数据通路、API 和样例均按 HiDevLab 实际分配的 SoC 对照官方资料。

## 第 2 周 · 归约、归一化与 msprof

- [ ] **Lab 05｜ReduceSum。** 完成单 Tile 和跨 Tile 两版，FP32 累加。对比 PyTorch 参考，覆盖尾块和正负混合输入，记录部分和如何合并。
- [ ] **Lab 06｜Softmax。** 先做行内 FP32 参考，再做单行稳定版本，按 max → subtract → exp → sum → normalize 推进。覆盖全相等输入和幅值较大的输入，检查行和与误差。跨 Tile Softmax 留作延伸。
- [ ] **Lab 07｜RMSNorm 主项目。** 先完成 FP16 输入、FP32 平方与归约、FP16 输出的 RMSNorm，再实现 Fused Add + RMSNorm。实现前固定 residual add 的舍入位置、epsilon、gamma 类型，以及是否额外返回更新后的 residual。用完全相同的语义做参考实现和性能比较。小 token 数先按行分核，记录 M=1 时单行映射的并行度限制。
- [ ] **Lab 08｜msprof。** 先用 Vector Add 练习定位 Kernel 和耗时，再采集 RMSNorm 的性能数据。在 HiDevLab 实验终端确认 `msprof` 可用，并以一次小样例验证当前环境可运行的采集模式。若采集受限，记录限制，先保留设备计时或同步后的调用端计时。优先对比 Kernel 时间、每核工作量、搬运与计算重叠，按型号和采集模式选可用计数器。对照之前 vLLM-Ascend 的 CPU/NPU 时间线，区分单算子设备时间与框架调度、Launch 开销。

每周代码阅读练习选一段官方 Add 或 Reduce 实现。标注每个缓冲区何时分配、读写、释放，以及每核处理哪一段输入。用这个办法为一项历史社区任务写简短的实现草图。

## 第 3 周 · 完成 RMSNorm，补足 Cube 与量化基础

### RMSNorm 验收

| 项目 | 执行方法 |
| --- | --- |
| 首轮形状 | hidden size 1,024、4,096、8,192 × token 数 1、32、512 |
| 扩展形状 | hidden size 2,048、16,384，token 数 8、128、2,048，再从当前 Qwen 部署配置读取实际 hidden size 补一组 |
| 正确性 | 参考实现用 FP32 做归约，并匹配输出和 residual 的 dtype 语义。覆盖全零、小幅值、幅值较大的有限输入及尾块。记录 max abs error 和 atol/rtol，解释误差与输出 dtype 的关系 |
| 基线 | CPU PyTorch 参考用于验精度。NPU 上对比同语义拆分实现与自定义融合版。当前 CANN/torch_npu 若提供同语义融合算子，再加入官方基线 |
| 性能 | 同一轮基线与优化版在 HiDevLab 的同一实验环境、同一张卡上测试，保持 shape、dtype 和编译条件一致。若更换环境，记录新分配的 SoC 和 CANN 版本，并在该环境重跑基线。先 warm-up，用设备计时或同步后的计时区间，分别记录 Kernel 时间和调用端延迟。每组从 20 次预热、100 次测量起步，报告 p50/p95 和单位。采样与正式计时分开 |
| 优化证据 | 至少保留 baseline 与一个优化版本，用表格说明延迟、按输入输出估算的 GM 流量及误差。若没有加速，记录出现回退的形状和可定位的原因 |

- [ ] **Lab 09｜GEMV / Matmul。** 使用 Ascend C Matmul 高阶 API 跑官方样例，理解 Host Tiling、矩阵布局与 Cube 路径。固定 N、K（例如均为 4,096，按样例约束取值），先扫 M=1、32、512，时间允许再加 8、128、2,048。记录延迟和按 `2MNK/time` 估算的吞吐。遇到 M=1 的 API 或对齐约束时记录实际计算形状，另测受支持的 GEMV 或最小合法 M。ND/NZ 优先读现有代码和采样。
- [ ] **Lab 10｜Quant / Dequant。** 先做 per-tensor 对称 INT8 量化与反量化小样例，明确 scale、舍入规则和裁剪范围，覆盖零输入与饱和边界。再选做 per-channel scale。结合正在用的 W8A8 模型，梳理激活量化、权重 scale、INT32 累加和输出反量化的位置。量化 Matmul 留到官方进阶样例。

## 第 4 周 · KV Cache、MoE 与社区任务

- [ ] **Lab 11｜KV Cache Slot Mapping。** 写一版 Python reference，再在真机实现地址计算。对每个有效 token，用 `logical_block = position // block_size` 查当前序列的 `block_table`，按 `slot = physical_block * block_size + position % block_size` 计算物理 slot。明确无效位置的哨兵和越界语义，覆盖跨页、非连续物理页、不同序列、多 token 和 padding。首版聚焦读 block table 与写 slot 输出。随后再按任务需求评估 Gather、KV Scatter 和融合。
- [ ] **Lab 12｜MoE Token Routing。** 从预先给好的 top-k expert IDs 开始，做 expert 计数、前缀和、token 重排与反向映射。覆盖空 expert、热点 expert 和 top-k>1 时同一 token 的多条路由。先交付 Python 参考与小规模对拍，时间允许把重排部分做成 Ascend C Kernel。
- [ ] **社区任务评估。** 用 xLLM 稠密 `block_table` 地址翻译任务练习，逐项核对真实输入输出、目标 SoC、验收 shape、参考实现、精度与性能门槛，再确定与 Lab 11 的复用范围。写一页任务评估，附真机结果和预计工程改动。如有合适入口，把最小实现和复现方法整理成可供维护者 review 的改动。
- [ ] **框架接入选做。** RMSNorm 和 Slot Mapping 二选一，按官方课程接入 PyTorch，验证至少一组实际调用和输出。记录自定义算子打包、注册和调用链，并测 Python 端到端开销。

## Inference Lab 产物与面试复盘

在 `llm-inference-lab/04-ascend-c/` 下维护 `README.md`、本学习计划，以及从 `00-environment/` 到 `12-moe-routing/` 的实验目录。开始做具体实验时再建立该目录。小实验至少保留一条可重复的运行命令、测试输入和结果。RMSNorm 主实验补齐源码、参考实现、对拍脚本、benchmark、原始采样数据及结果表。性能表使用 `shape | dtype | 核数 | tile | buffer | p50/p95 | 误差 | 备注`。

四周结束时，准备三段面试讲解。

1. 以 Vector Add 解释实验所用 SoC 的数据通路、两级 Tiling、尾块和双缓冲的收益条件。
2. 以 RMSNorm 的实测结果解释融合如何影响 GM 读写、Launch 次数和不同 token 数下的延迟。
3. 以 Slot Mapping 解释 logical block、physical block 和 slot 的关系，以及如何把参考实现变成可验证的 NPU 算子。

## 资料与查阅顺序

| 优先级 | 资料 | 用法 |
| --- | --- | --- |
| P0 | [CANN Learning Hub](https://gitcode.com/cann/cann-learning-hub) | 找官方课程和练习 |
| P0 | [Ascend C 算子开发指南](https://asc.gitcode.com/guide/) | 查硬件、编程模型和接口适用范围，按 Lab 00 版本记录选文档 |
| P0 | [asc-devkit](https://gitcode.com/cann/asc-devkit) | 查示例与接口实现，对照 Toolkit 对应的版本或 tag |
| P0 | [CANN 官方标准课程](https://gitcode.com/cann/cann-learning-hub/blob/master/standard_course/03-cann-signature-courses/README.md) | 对照 add_rms_norm、quant-matmul 和 PyTorch 集成 |
| P0 | [昇腾 Profiling 文档入口示例](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/devaids/Profiling/atlasprofiling_16_0012.html) | 查采集模式，实际命令以已安装版本为准 |
| P1 | [上海交大 HPC Ascend C 入门](https://xflops.sjtu.edu.cn/hpc-start-guide/ascend/ascend-c/) | 辅助理解 Kernel 编写及构建运行流程 |
| P1 | [CANN 历史竞赛](https://gitcode.com/cann/cann-ops-competitions) · [xLLM 社区任务](https://www.hiascend.com/activities/task-center/details/404250b6e18c4c3b853c73526ed0570f?menu=guide) | 练习读任务书与梳理验收边界 |
