"""Trace GPU KV blocks and prefix reuse; use --metadata-only for the CPU demo."""
import argparse
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.utils.context import get_context


def show(label, manager, seq):
    refs = {i: manager.blocks[i].ref_count for i in sorted(manager.used_block_ids)}
    print(f"{label}: tokens={len(seq)} cached={seq.num_cached_tokens} "
          f"blocks={seq.block_table} used={len(manager.used_block_ids)} refs={refs}")


def trace_metadata():
    manager = BlockManager(8, Sequence.block_size)
    print("Metadata only: no model forward, no actual K/V tensors")
    a = Sequence([10] * 256)
    manager.allocate(a, manager.can_allocate(a))
    a.num_scheduled_tokens = 256
    manager.hash_blocks(a)
    a.num_cached_tokens = 256
    show("A: prefill 256 positions (simulated)", manager, a)
    assert len(a.block_table) == 1

    # Match scheduler ordering: sample first, allocate before next decode.
    a.append_token(20)
    show("A: sampled position 256, before decode allocation", manager, a)
    manager.may_append(a)
    show("A: next decode allocated a block", manager, a)
    assert len(a.block_table) == 2 and a.num_cached_tokens == 256

    b = Sequence([10] * 256 + [30])
    hits = manager.can_allocate(b)
    manager.allocate(b, hits)
    show(f"B: same first 256 tokens, cached_blocks={hits}", manager, b)
    shared = a.block_table[0]
    assert hits == 1 and b.num_cached_tokens == 256
    assert b.block_table[0] == shared and b.block_table[1] != a.block_table[1]
    assert manager.blocks[shared].ref_count == 2

    c = Sequence([11] + [10] * 255 + [30])
    hits = manager.can_allocate(c)
    manager.allocate(c, hits)
    show(f"C: changed first token, cached_blocks={hits}", manager, c)
    assert hits == 0
    manager.deallocate(c)
    manager.deallocate(a)
    show("A: released; B still holds the shared block", manager, a)
    assert manager.blocks[shared].ref_count == 1
    manager.deallocate(b)
    show("B: released", manager, b)
    assert not manager.used_block_ids
    print("PASS: boundary allocation, prefix sharing, reference counts and release")


def trace_gpu(model: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU experiment requires CUDA; use --metadata-only for the CPU demo")
    print(f"GPU experiment: device={torch.cuda.get_device_name()} model={model.resolve()}", flush=True)
    llm = LLM(
        str(model.resolve()), enforce_eager=True, tensor_parallel_size=1,
        max_model_len=512, max_num_batched_tokens=512, max_num_seqs=8,
        gpu_memory_utilization=0.8,
    )
    scheduler = llm.scheduler
    manager = scheduler.block_manager
    runner = llm.model_runner
    size = manager.block_size
    print(f"actual KV tensor: shape={tuple(runner.kv_cache.shape)} "
          f"dtype={runner.kv_cache.dtype} device={runner.kv_cache.device}")

    # Tokenizer 生成合法 token ID，随后按 token 边界截取，确保共享前缀精确相同。
    seed_ids = llm.tokenizer.encode("Explain how a GPU processes data. ", add_special_tokens=False)
    assert seed_ids
    prefix = (seed_ids * (size // len(seed_ids) + 1))[:size]
    suffix = llm.tokenizer.encode("Why?", add_special_tokens=False)[0]
    changed = llm.tokenizer.encode("Different", add_special_tokens=False)[0]
    assert changed != prefix[0]
    prompt_b = prefix + [suffix]
    prompt_c = [changed] + prefix[1:] + [suffix]
    labels = {}
    captured = {}

    # 只读 hook：在 sampler 修改 logits 前保存原值和真实 GPU 地址映射。
    def observe_sampler(module, inputs):
        captured["logits"] = inputs[0].detach().float().cpu().clone()
        context = get_context()
        captured["slots"] = context.slot_mapping.cpu().tolist()
        captured["tables"] = (
            None if context.block_tables is None else context.block_tables.cpu().tolist()
        )

    hook = runner.sampler.register_forward_pre_hook(observe_sampler)

    def add(label, ids, max_tokens):
        llm.add_request(ids, SamplingParams(temperature=0.6, max_tokens=max_tokens, ignore_eos=True))
        seq = scheduler.waiting[-1]
        labels[seq.seq_id] = label
        return seq

    def reset_idle_scheduler(token_budget=512):
        nonlocal scheduler, manager
        assert llm.is_finished() and not manager.used_block_ids
        # 对照实验从空的块索引开始；旧 GPU 数值无需清零，新输入会覆盖其有效槽位。
        scheduler = Scheduler(runner.config)
        scheduler.max_num_batched_tokens = token_budget
        manager = scheduler.block_manager
        llm.scheduler = scheduler
        print(f"CONTROL: fresh scheduler/block index, token_budget={token_budget}")

    def execute():
        seqs, is_prefill = scheduler.schedule()
        for seq in seqs:
            show(f"before {labels[seq.seq_id]} {'prefill' if is_prefill else 'decode'}", manager, seq)
        # 保留 postprocess 可能清空的块表；不改调度策略和请求缓存计数。
        before = {seq.seq_id: (seq.num_cached_tokens, seq.num_scheduled_tokens, seq.block_table[:])
                  for seq in seqs}
        captured.clear()
        token_ids = runner.call("run", seqs, is_prefill)
        logits = captured["logits"]
        expected_slots = []
        for seq in seqs:
            cached, scheduled, table = before[seq.seq_id]
            expected_slots.extend(table[p // size] * size + p % size
                                  for p in range(cached, cached + scheduled))
        assert captured["slots"] == expected_slots
        print(f"  actual GPU slots={expected_slots[:4]}...{expected_slots[-4:]} "
              f"count={len(expected_slots)} block_tables={captured['tables']}")
        scheduler.postprocess(seqs, token_ids, is_prefill)
        for seq, token in zip(seqs, token_ids):
            show(f"after {labels[seq.seq_id]} sampled={token} status={seq.status.name}", manager, seq)
        return seqs, is_prefill, before, logits

    try:
        # 先在空缓存中完整计算 B，保存相同输入的 logits 作为参考。
        reference = add("B-cold-reference", prompt_b, 1)
        torch.manual_seed(0)
        seqs, prefill, before, cold_logits = execute()
        assert prefill and seqs == [reference]
        assert before[reference.seq_id][:2] == (0, size + 1)
        assert reference.is_finished and not manager.used_block_ids

        # 独立的空缓存分块对照：256+1，由正常调度器完成，未复用其他请求。
        # 与 A→B 复用使用相同的计算形状，分离 BF16 分块数值差异和复用错误。
        reset_idle_scheduler(size)
        chunked = add("B-cold-chunked-reference", prompt_b, 1)
        seqs, prefill, before, _ = execute()
        assert prefill and seqs == [chunked]
        assert before[chunked.seq_id][:2] == (0, size)
        assert chunked.num_completion_tokens == 0
        torch.manual_seed(0)
        seqs, prefill, before, chunked_logits = execute()
        assert prefill and before[chunked.seq_id][:2] == (size, 1)
        assert chunked.is_finished and not manager.used_block_ids
        reset_idle_scheduler()

        # A 的提示词恰好占满一块，真实 prefill 后留下待输入的第 257 个 token。
        a = add("A", prefix, 4)
        seqs, prefill, before, _ = execute()
        assert prefill and seqs == [a] and a.num_cached_tokens == size
        assert len(a) == size + 1 and len(a.block_table) == 1
        shared = a.block_table[0]
        prefix_kv = runner.kv_cache[:, :, shared].detach().clone()
        assert torch.isfinite(prefix_kv).all().item()

        # A 仍在运行时加入 B：共享完整前缀，但使用独立的尾块。
        b = add("B-shared-prefix", prompt_b, 3)
        torch.manual_seed(0)
        seqs, prefill, before, warm_logits = execute()
        assert prefill and seqs == [b]
        assert before[b.seq_id][:2] == (size, 1)
        assert b.block_table[0] == shared and len(b.block_table) == 2
        assert manager.blocks[shared].ref_count == 2
        assert captured["tables"] is not None
        assert torch.equal(prefix_kv, runner.kv_cache[:, :, shared])
        # 保留原阈值，与独立的同形状分块对照比较；整段参考的差异单独报告。
        full_chunked_error = (cold_logits - chunked_logits).abs().max().item()
        full_warm_error = (cold_logits - warm_logits).abs().max().item()
        reuse_error = (chunked_logits - warm_logits).abs().max().item()
        probability_error = (warm_logits.softmax(-1) - chunked_logits.softmax(-1)).abs().max().item()
        print(f"DIAGNOSTIC max_logit_error: full_vs_chunked={full_chunked_error:.6f} "
              f"full_vs_reused={full_warm_error:.6f} chunked_vs_reused={reuse_error:.6f} "
              f"chunked_vs_reused_probability_error={probability_error:.6f}")
        torch.testing.assert_close(warm_logits, chunked_logits, atol=0.125, rtol=0.02)
        assert probability_error <= 0.005, probability_error
        print(f"CHECK prefix reuse: computed {size + 1} -> 1 token; "
              f"max_logit_error_vs_chunked={reuse_error:.6f} "
              f"max_probability_error={probability_error:.6f} "
              f"sampled_tokens full={reference.last_token} "
              f"chunked={chunked.last_token} reused={b.last_token}")

        c = add("C-changed-first-token", prompt_c, 2)
        seqs, prefill, before, _ = execute()
        assert prefill and seqs == [c]
        assert before[c.seq_id][:2] == (0, size + 1)
        assert shared not in c.block_table

        saw_boundary = saw_shared_survivor = False
        while not llm.is_finished():
            seqs, prefill, before, _ = execute()
            assert not prefill
            if not saw_boundary:
                assert len(before[a.seq_id][2]) == 2
                assert before[a.seq_id][2][1] != b.block_table[-1]
                saw_boundary = True
            if b.is_finished and not a.is_finished:
                assert manager.blocks[shared].ref_count == 1
                assert shared in manager.used_block_ids
                saw_shared_survivor = True
        assert saw_boundary and saw_shared_survivor
        for seq in (a, b, c):
            assert seq.is_finished and seq.num_completion_tokens == seq.max_tokens
            assert not seq.block_table and seq.num_cached_tokens == 0
            print(f"result {labels[seq.seq_id]}: tokens={seq.completion_token_ids} "
                  f"text={llm.tokenizer.decode(seq.completion_token_ids)!r}")
        assert not manager.used_block_ids
        print("PASS: real GPU boundary allocation, prefix reuse, logits consistency, "
              "reference counts and release", flush=True)
    finally:
        hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface" / "Qwen3-0.6B")
    parser.add_argument("--metadata-only", action="store_true", help="Run the original CPU metadata demo")
    args = parser.parse_args()
    if args.metadata_only:
        trace_metadata()
    else:
        trace_gpu(args.model)


if __name__ == "__main__":
    main()
