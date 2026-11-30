# Lab 00 · HiDevLab 环境与 Vector Add 验证

2026-11-30 在 HiDevLab A2 vNPU 上完成官方 Ascend C Vector Add 的编译、执行和正确性校验。普通运行和 `msprof op` 下的运行均输出 `test pass!`。本次 `msprof op` 生成了报告，L2 cache evict 数据缺失。

## 环境

| 项目 | 实测值 |
| --- | --- |
| 平台与镜像 | HiDevLab A2 · CANN 9.2.2 · Ubuntu 22.04.5 · `aarch64` |
| 设备 | `910B4-1vir05_1c_16g`，可见 HBM 16 GiB，`npu-smi` 显示设备 5、健康状态 `OK` |
| 编译工具链 | `bisheng` 基于 Clang 15.0.5，位于 `/usr/local/Ascend/cann-9.2.2/bin/bisheng`。CMake 3.22.1，GNU C++ 11.4.0 |
| 样例版本 | `cann/asc-devkit` 提交 `d4054ffb`，目录 `examples/01_simd_cpp_api/00_introduction/01_add/add` |
| 编译目标 | `dav-2201`，NPU 模式 |

## 复现命令

在 HiDevLab 远端终端执行。已有 `asc-devkit` 时可从进入仓库的命令开始。

```bash
cd /workspace
git clone --depth 1 https://gitcode.com/cann/asc-devkit.git
cd asc-devkit
git rev-parse --short HEAD
cd examples/01_simd_cpp_api/00_introduction/01_add/add
cmake -S . -B build -DCMAKE_ASC_ARCHITECTURES=dav-2201 &&
cmake --build build --parallel 2 &&
./build/demo
msprof op ./build/demo
```

浅克隆会取默认分支当时的最新提交。复现实测版本时，确认 `HEAD` 为 `d4054ffb`。 [官方样例](https://gitcode.com/cann/asc-devkit/blob/d4054ffb/examples/01_simd_cpp_api/00_introduction/01_add/add/README.md)

## 正确性结果

CMake 完成配置，`bisheng` 编译 `add.asc` 并链接出 `demo`。普通运行与采集运行均通过样例的参考结果校验，终端输出如下。

```text
Output: 0 0.3 0.6 0.9 1.2 1.5 1.8 2.1 2.4 2.7 3 3.3 3.6 3.9 4.2 4.5 4.8 5.1 5.4 5.7 ...
Golden: 0 0.3 0.6 0.9 1.2 1.5 1.8 2.1 2.4 2.7 3 3.3 3.6 3.9 4.2 4.5 4.8 5.1 5.4 5.7 ...
test pass!
```

## 算子级性能采集

| 项目 | 本次报告 |
| --- | --- |
| 算子 | `add_custom`，类型 `vector` |
| Task Duration | `1.660033 µs`（本次采集报告值） |
| Block Dim | `8`，为本次报告记录的启动配置 |
| Device Id | `0`（采集进程所见编号） |
| 预热 | `msprof op` 日志显示 5 次 |

采集和解析流程结束并生成报告。期间 L2 采集通道 47 启动失败，解析阶段无法读取 `L2Cache.bin`，因此本次没有可用的 L2 cache evict 数据。虽然日志显示保存了 `L2Cache` 指标文件，该结果仍有字段缺失。`1.660033 µs` 用于记录本次采集，暂未做重复测量或整卡对照。

原始报告位于远端 `/workspace/asc-devkit/examples/01_simd_cpp_api/00_introduction/01_add/add/OPPROF_20261130123715_DJBCIDXOIRSRXXKL`。本页依据终端输出记录，尚未核对报告文件内容。
