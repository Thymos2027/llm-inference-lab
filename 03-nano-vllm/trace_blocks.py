"""Inspect real block metadata without loading a model or calculating K/V."""
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


def show(label, manager, seq):
    refs = {i: manager.blocks[i].ref_count for i in sorted(manager.used_block_ids)}
    print(f"{label}: tokens={len(seq)} cached={seq.num_cached_tokens} "
          f"blocks={seq.block_table} used={len(manager.used_block_ids)} refs={refs}")


def main():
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


if __name__ == "__main__":
    main()
