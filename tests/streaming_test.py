from pathlib import Path

import pytest
import torch

from tinyinfra.engine.loader import load_model
from tinyinfra.engine.quant.linear import QuantLinear
from tinyinfra.engine.quant.router import QuantTensor

MODEL = "weights/qwen"
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(not (Path(MODEL) / "model.safetensors").is_file(), reason="model not downloaded"),
]


def test_layer_placement():
    m = load_model(MODEL, device="cuda", dtype=torch.float16, gpu_layers=12)
    layers = m.model.model.layers
    assert layers[0].self_attn.q_proj.weight.device.type == "cuda"
    assert layers[-1].self_attn.q_proj.weight.device.type == "cpu"
    assert m.model.model.offload.gpu_layers == 12


def test_offload_forward_matches_eager():
    from tinyinfra.engine.cache_manager import KVCacheManager

    eager = load_model(MODEL, device="cuda", dtype=torch.float16)
    # default load keeps every layer on GPU and attaches no offload state
    assert getattr(eager.model.model, "offload", None) is None
    assert all(p.device.type == "cuda" for layer in eager.model.model.layers for p in layer.parameters())
    offloaded = load_model(MODEL, device="cuda", dtype=torch.float16, gpu_layers=12)
    c = eager.config
    hd = c.hidden_size // c.num_attention_heads
    ids = torch.tensor([[785, 6722, 315, 9625, 374]], device="cuda", dtype=torch.int32)
    bi = torch.zeros(1, device="cuda", dtype=torch.int32)
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
    fr = torch.outer(torch.arange(128, device="cuda", dtype=torch.float32), inv)
    cosa, sina = fr.cos().contiguous(), fr.sin().contiguous()
    outs = {}
    for name, model, nlayers in [("eager", eager.model, c.num_layers), ("offload", offloaded.model, 12)]:
        kv = KVCacheManager(1, 128, nlayers, c.num_key_value_heads, hd, 16,
                            torch.device("cuda"), torch.float16)
        with torch.no_grad():
            outs[name] = model(ids, bi, kv, cosa, sina)
        assert torch.isfinite(outs[name]).all()
    torch.testing.assert_close(outs["offload"], outs["eager"], atol=0.05, rtol=0.01)


def test_quant_linear_cpu_w8a16():
    torch.manual_seed(0)
    qw = torch.randint(0, 256, (16, 8), dtype=torch.uint8)
    scales = torch.rand(1, 8) * 0.01 + 0.005
    qt = QuantTensor(scheme="W8A16", qweight=qw, scales=scales.half(),
                     zeros=torch.full((1, 8), 128, dtype=torch.uint8), group=16)
    x = torch.randn(3, 16).half()
    ref = (x.float() @ ((qw.float() - 128) * scales.float())).half()
    torch.testing.assert_close(QuantLinear(qt)(x), ref, atol=0.02, rtol=0.01)


def test_quant_linear_cpu_w4a16():
    torch.manual_seed(0)
    qw = torch.randint(0, 2**31 - 1, (2, 8), dtype=torch.int32)
    qz = torch.full((1, 1), 0x77777777, dtype=torch.int32)
    scales = torch.rand(1, 8) * 0.01 + 0.005
    qt = QuantTensor(scheme="W4A16", qweight=qw, qzeros=qz, scales=scales.half(), group=16)
    x = torch.randn(2, 16).half()
    w = torch.empty(16, 8)
    for k in range(16):
        for n in range(8):
            wv = ((int(qw[k // 8, n]) >> ((k % 8) * 4)) & 0xF) - 8
            w[k, n] = wv * scales[0, n].item()
    ref = (x.float() @ w).half()
    torch.testing.assert_close(QuantLinear(qt)(x), ref, atol=0.02, rtol=0.01)
