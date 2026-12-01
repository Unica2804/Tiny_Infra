import pytest
import torch

from tinyinfra.engine.cache_manager import KVCacheManager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_decode_insert_roundtrip():
    dev = torch.device("cuda")
    kv = KVCacheManager(2, 128, 2, 2, 64, 16, dev, torch.float16)
    bi = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    k = torch.randn(2, 2, 20, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    kv.allocate_and_insert(0, bi, k, v)
    kv.seq_len[bi] += 20
    saved = kv.key_cache.clone()

    for t in range(4):
        kd = torch.randn(2, 2, 1, 64, device="cuda", dtype=torch.float16)
        vd = torch.randn_like(kd)
        kv.allocate_and_insert(0, bi, kd, vd)
        kv.seq_len[bi] += 1
        for s in range(2):
            pos, pb, off = 20 + t, kv.block_tables[s, (20 + t) // 16].item(), (20 + t) % 16
            assert torch.equal(kv.key_cache[0, pb, :, off, :], kd[s, :, 0, :])
            assert torch.equal(kv.value_cache[0, pb, :, off, :], vd[s, :, 0, :])

    for s in range(2):
        for t in range(20):
            pb, off = kv.block_tables[s, t // 16].item(), t % 16
            assert torch.equal(kv.key_cache[0, pb, :, off, :], saved[0, pb, :, off, :])

    kv.free_batch_slot(0)
    kd = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.float16)
    kv.allocate_and_insert(0, bi[:1], kd, kd)
    pb, off = kv.block_tables[0, 0].item(), 0
    assert torch.equal(kv.key_cache[0, pb, :, off, :], kd[0, :, 0, :])
