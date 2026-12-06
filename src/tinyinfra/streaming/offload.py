import torch

from tinyinfra.engine.cache_manager import KVCacheManager


class LayerOffload:
    def __init__(self, gpu_layers: int, total_layers: int):
        self.gpu_layers = gpu_layers
        self.total_layers = total_layers
        self.cpu_kv_cache = None
        self.cos_cache = None
        self.sin_cache = None

    def prepare(self, gpu_kv, batch_indices, pos_id, cos_cache, sin_cache):
        # create the CPU cache and RoPE tables once
        if self.cpu_kv_cache is None:
            self.cpu_kv_cache = KVCacheManager(
                gpu_kv.max_batch_size,
                gpu_kv.max_seq_len,
                self.total_layers - self.gpu_layers,
                gpu_kv.num_kv_heads,
                gpu_kv.head_dim,
                gpu_kv.block_size,
                torch.device("cpu"),
                gpu_kv.key_cache.dtype,
            )
            self.cos_cache = cos_cache.detach().cpu()
            self.sin_cache = sin_cache.detach().cpu()

        # align CPU sequence lengths with the GPU cache
        cpu_bi = batch_indices.detach().to("cpu")
        self.cpu_kv_cache.seq_len[cpu_bi] = gpu_kv.seq_len[batch_indices].detach().to("cpu")
        return (
            self.cpu_kv_cache,
            cpu_bi,
            pos_id.detach().to("cpu"),
            self.cos_cache,
            self.sin_cache,
        )

    def free_batch_slot(self, slot_idx: int):
        if self.cpu_kv_cache is not None:
            self.cpu_kv_cache.free_batch_slot(slot_idx)
