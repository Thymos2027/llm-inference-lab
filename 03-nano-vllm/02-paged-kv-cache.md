# 第二课：分页 KV cache 与前缀复用

第一课已完成解释验收。本课目标：解释逻辑位置如何映射到物理缓存块，以及多个请求如何共享完整前缀块。

## 先预测，再运行

从学习仓库根目录执行：

```powershell
uv run .\03-nano-vllm\trace_blocks.py
```

脚本使用相邻 nano-vLLM 仓库的真实 Sequence 和 BlockManager，但不加载模型、不运行前向、不创建 K/V 张量。prefill 完成后的计数和哈希由脚本模拟，因此 PASS 只验收块管理元数据，不证明模型输出正确或实际注意力复用正确。

block_size=256，物理池固定为 8 块；token 数组是人工构造的，不经过 tokenizer。

先预测：

1. A 有 256 个提示词 token，需要几个块？
2. A 刚采样出第 257 个 token 时，为什么块表暂时仍只有一个块？下轮 decode 前会怎样？
3. B 的前 256 个 token 与 A 相同，最后一个不同，需要新增几个物理块？
4. 释放 A 后，B 共享的块能否被回收？

## 2026-11-18 运行结果

| 时刻 | 请求块表 | 已用物理块数 | 观察 |
| --- | --- | ---: | --- |
| A 模拟完成 256-token prefill | [0] | 1 | cached=256 |
| A 采样出第 257 个 token | [0] | 1 | 新 token 尚未进入模型 |
| 下轮 decode 前分配 | [0, 1] | 2 | 为逻辑位置 256 准备空间 |
| B 输入相同完整前缀加不同末 token | [0, 2] | 3 | cached=256；块 0 引用数为 2 |
| C 改动首 token | [3, 4] | 5 | 无前缀命中，cached=0 |
| 释放 C、A | A 为 []，B 仍为 [0, 2] | 2 | 块 0 引用数降为 1 |
| 释放 B | [] | 0 | 所有物理块归还 |

## 地址映射

对于逻辑 token 位置 p（从 0 开始）：

```python
logical_block = p // 256
physical_block = block_table[logical_block]
offset = p % 256
slot = physical_block * 256 + offset
```

B 的 block_table=[0, 2]：位置 255 在物理块 0 的偏移 255；位置 256 在物理块 2 的偏移 0，对应展平槽位 512。物理块无需连续。

块表保存地址映射；K/V 数值在 ModelRunner 的 kv_cache 中。不要把 block_table 当成 K/V 张量。

## 对照源码

源码位于相邻的 `D:\Coding\nano-vllm\nanovllm`：

- `engine/sequence.py`：num_blocks 向上取整；last_block_num_tokens 表示最后一个逻辑块包含多少 token。
- `engine/block_manager.py`：may_append 在 len(seq) % block_size == 1 时分配新块；hash_blocks 为已计算的完整块建立哈希；can_allocate 查找可复用前缀。
- 前缀哈希包含前一个块的哈希，因此后续块内容相同也不意味着可以跨不同前缀复用。
- can_allocate 遍历 range(seq.num_blocks - 1)，此实现保留最后一个逻辑块重新计算。256-token 的完全相同提示词也不会直接复用它唯一的块；257-token 输入才会尝试复用首个完整块。
- deallocate 减少引用数，仅在引用数为零时归还物理块，同时清空该请求的缓存计数与块表。归还块不等于擦除底层 K/V 数值；完整块的哈希记录可能继续用于前缀缓存。
- `layers/attention_windows.py`：_cache_tokens 使用上述映射收集 K/V。

## 自己解释后再进入下一课

- 为什么 A 和 B 合计有四个逻辑块，却只占三个物理块？
- B 的逻辑位置 256 映射到哪个物理槽位？
- 为什么 A 释放后块 0 仍不能加入空闲队列？
- 为什么仅比较后一个块的 token 内容不足以判断前缀可复用？
- 为什么本实验中的 cached=256 不能作为实际 K/V 已计算的证据？

练习：把 B 的首 token 改成 11，预测前缀命中和占用块数，再修改相应断言验证，最后恢复。下一步再把这些观察接到真实模型前向，验证分页读取与复用后的输出一致性。
