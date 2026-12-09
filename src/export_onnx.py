import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PolisConfig, PolisWeaveModel, apply_rope


class PolisOnnxStep(nn.Module):
    """
    WebGPU / ONNX Runtime Web uyumlu tek-grafikli (Prefill + KV-Cache Decode) sarmalayıcı.
    Sıfır uzunluklu tensör hatasını önlemek için sütun 0 dummy maskeli KV slotu olarak kullanılır.
    """
    def __init__(self, net: PolisWeaveModel):
        super().__init__()
        self.net = net
        self.cfg = net.cfg
        self.head_dim = self.cfg.d_model // self.cfg.n_heads
        self.scale = self.head_dim ** -0.5

    def _run_attn(self, attn, x, pos_ids, attn_bias, ve, pk, pv):
        B, S, _ = x.shape
        q = attn.wq(x).view(B, S, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.wk(x).view(B, S, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.wv(x).view(B, S, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        if ve is not None and attn.ve_gate is not None:
            v = v + attn.ve_gate * ve.view(B, S, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        q = apply_rope(attn.q_norm(q), pos_ids, self.net.cos_cache, self.net.sin_cache)
        k = apply_rope(attn.k_norm(k), pos_ids, self.net.cos_cache, self.net.sin_cache)

        k_all = torch.cat([pk, k], dim=2)
        v_all = torch.cat([pv, v], dim=2)

        k_rep = k_all.repeat_interleave(attn.n_rep, dim=1) if attn.n_rep > 1 else k_all
        v_rep = v_all.repeat_interleave(attn.n_rep, dim=1) if attn.n_rep > 1 else v_all

        scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * self.scale + attn_bias.float()
        probs = F.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(B, S, -1)
        return attn.wo(out), k_all, v_all

    def _run_blk(self, blk, x, pos_ids, attn_bias, ve, pk, pv):
        a_out, nk, nv = self._run_attn(blk.attn, blk.n1(x), pos_ids, attn_bias, ve, pk, pv)
        x = x + a_out
        x = x + blk.mlp(blk.n2(x))
        return x, nk, nv

    def forward(self, input_ids: torch.Tensor, pos_ids: torch.Tensor, past_k: torch.Tensor, past_v: torch.Tensor, attn_bias: torch.Tensor):
        x0 = self.net.x0_norm(self.net.tok_emb(input_ids))
        ve = self.net.ve_emb(input_ids)
        x = x0
        new_ks, new_vs = [], []
        kv_i = 0

        if self.cfg.n_loops == 1:
            skips = []
            half = self.cfg.n_layers // 2
            for i, blk in enumerate(self.net.blocks):
                if i < half:
                    skips.append(x)
                else:
                    x = x + self.net.unet_lambdas[i - half] * skips[self.cfg.n_layers - 1 - i]
                x = x + self.net.x0_lambdas[i] * x0
                use_ve = ve if (i < 2 or i >= self.cfg.n_layers - 2) else None
                x, nk, nv = self._run_blk(blk, x, pos_ids, attn_bias, use_ve, past_k[kv_i], past_v[kv_i])
                new_ks.append(nk)
                new_vs.append(nv)
                kv_i += 1
        else:
            for i, blk in enumerate(self.net.prelude):
                x, nk, nv = self._run_blk(blk, x, pos_ids, attn_bias, ve if i == 0 else None, past_k[kv_i], past_v[kv_i])
                new_ks.append(nk); new_vs.append(nv); kv_i += 1
            x_pre = x
            for li in range(self.cfg.n_loops):
                x = x + self.net.loop_inj * x_pre + self.net.loop_step_emb[li]
                for blk in self.net.loop_blocks:
                    x, nk, nv = self._run_blk(blk, x, pos_ids, attn_bias, None, past_k[kv_i], past_v[kv_i])
                    new_ks.append(nk); new_vs.append(nv); kv_i += 1
            for i, blk in enumerate(self.net.coda):
                x, nk, nv = self._run_blk(blk, x, pos_ids, attn_bias, ve if i == len(self.net.coda) - 1 else None, past_k[kv_i], past_v[kv_i])
                new_ks.append(nk); new_vs.append(nv); kv_i += 1

        logits = self.net.softcap_logits(x[:, -1:, :])[:, 0, :]
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def export_model_to_onnx(net: PolisWeaveModel, out_prefix: str):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    net.eval().cpu()
    wrapper = PolisOnnxStep(net).eval()
    n_eff = net.cfg.n_layers if net.cfg.n_loops == 1 else (net.cfg.n_prelude + net.cfg.n_loop_layers * net.cfg.n_loops + net.cfg.n_coda)
    head_dim = net.cfg.d_model // net.cfg.n_heads

    # Örnek girdi: 1 dummy past + 6 prompt token
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    pos = torch.arange(6, dtype=torch.long).unsqueeze(0)
    pk = torch.zeros((n_eff, 1, net.cfg.n_kv_heads, 1, head_dim), dtype=torch.float32)
    pv = torch.zeros((n_eff, 1, net.cfg.n_kv_heads, 1, head_dim), dtype=torch.float32)
    bias = torch.zeros((1, 1, 6, 7), dtype=torch.float32)
    bias[:, :, :, 0] = -1e4

    fp32_path = f"{out_prefix}_fp32.onnx"
    int8_path = f"{out_prefix}_int8.onnx"

    torch.onnx.export(
        wrapper,
        (ids, pos, pk, pv, bias),
        fp32_path,
        input_names=["input_ids", "pos_ids", "past_k", "past_v", "attn_bias"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={
            "input_ids": {1: "cur_len"},
            "pos_ids": {1: "cur_len"},
            "past_k": {3: "past_len"},
            "past_v": {3: "past_len"},
            "attn_bias": {2: "cur_len", 3: "total_len"},
            "present_k": {3: "total_len"},
            "present_v": {3: "total_len"},
        },
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

    # Doğruluk testi: PyTorch vs ONNX FP32 vs ONNX INT8
    with torch.no_grad():
        pt_logits, _, _ = wrapper(ids, pos, pk, pv, bias)
        pt_np = pt_logits.numpy()

    for label, path in [("FP32", fp32_path), ("INT8", int8_path)]:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {
            "input_ids": ids.numpy(), "pos_ids": pos.numpy(),
            "past_k": pk.numpy(), "past_v": pv.numpy(), "attn_bias": bias.numpy(),
        })[0]
        max_diff = float(np.max(np.abs(pt_np - ort_out)))
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[ONNX:{label}] {path} ({mb:.2f} MB) | max_logit_diff={max_diff:.4f}")

    return fp32_path, int8_path
