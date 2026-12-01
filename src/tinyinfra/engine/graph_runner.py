import torch

from tinyinfra.engine.cache_manager import KVCacheManager
from tinyinfra.models.qwen_2 import Qwen2ForCausalLM


class GraphRunner:
    def __init__(self, model, kv_cache, cos_cache, sin_cache, buckets=(1, 2, 4, 8)):
        self.model = model
        self.kv = kv_cache
        self.cos, self.sin = cos_cache, sin_cache
        self.buckets = buckets
        self.vocab = model.lm_head.out_features
        self.graphs = {}
        self.buffers = {}
        for b in buckets:
            ids = torch.zeros((b, 1), device="cuda", dtype=torch.int32)
            bi = torch.zeros(b, device="cuda", dtype=torch.int32)
            g = torch.cuda.CUDAGraph()
            static = {}
            with torch.no_grad():
                for _ in range(3):
                    model(ids, bi, kv_cache, cos_cache, sin_cache)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                static["ids"] = ids
                static["bi"] = bi
                static["logits"] = model(ids, bi, kv_cache, cos_cache, sin_cache)
            self.graphs[b] = g
            self.buffers[b] = static

    def replay(self, tokens, batch_indices):
        n = tokens.shape[0]
        b = next(x for x in self.buckets if x >= n)
        st = self.buffers[b]
        # padded slots use the reserved block; no host state of real slots touched
        for s in range(n, min(b, self.kv.max_batch_size)):
            self.kv.block_tables[s, 0] = self.kv.reserved_block
            self.kv.seq_len[s] = 1
        st["ids"][:n] = tokens
        st["bi"][:n] = batch_indices
        self.graphs[b].replay()
        return st["logits"][:n]
