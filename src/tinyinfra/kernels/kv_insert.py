import triton
import triton.language as tl


@triton.jit
def kv_insert_decode(
    K, V, new_k, new_v, seq_len, block_tables, free_blocks, free_counter,
    layer_idx,
    stride_bt_b, stride_bt_s,
    BLOCK_SIZE: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NB: tl.constexpr, MAX_SEQ: tl.constexpr, BLOCK_D: tl.constexpr,
):
    slot = tl.program_id(0)

    # token position from device state
    pos = tl.load(seq_len + slot)
    if pos >= MAX_SEQ:
        return
    logical = pos // BLOCK_SIZE
    off = pos % BLOCK_SIZE

    # allocate block on device when missing
    table_ptr = block_tables + slot * stride_bt_b + logical * stride_bt_s
    phys = tl.load(table_ptr)
    if phys == -1:
        old = tl.atomic_add(free_counter, -1)
        phys = tl.load(free_blocks + tl.maximum(old - 1, 0))
        phys = tl.where(old > 0, phys, -1)
        tl.store(table_ptr, phys)

    # copy K and V into the cache
    heads = tl.arange(0, H)
    dims = tl.arange(0, BLOCK_D)
    mask = (dims < D) & (phys >= 0)
    dst = ((layer_idx * NB + phys) * (H * BLOCK_SIZE * D)
           + heads[:, None] * (BLOCK_SIZE * D) + off * D + dims[None, :])
    src = slot * (H * D) + heads[:, None] * D + dims[None, :]
    tl.store(K + dst, tl.load(new_k + src, mask=mask[None, :], other=0), mask=mask[None, :])
    tl.store(V + dst, tl.load(new_v + src, mask=mask[None, :], other=0), mask=mask[None, :])
