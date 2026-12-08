from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PolisConfig:
    vocab_size: int = 328
    max_seq_len: int = 1280
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1152
    n_layers: int = 16
    n_prelude: int = 2
    n_loop_layers: int = 4
    n_loops: int = 1
    n_coda: int = 2
    mtp_depth: int = 3
    rope_theta: float = 10000.0
    softcap: float = 30.0
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def precompute_rope(max_len: int, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, pos_ids: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor) -> torch.Tensor:
    pos = pos_ids.clamp(0, cos_cache.size(0) - 1)
    cos = cos_cache[pos].unsqueeze(1)
    sin = sin_cache[pos].unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., : xf.size(-1) // 2], xf[..., xf.size(-1) // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class CausalPrefixAttention(nn.Module):
    def __init__(self, cfg: PolisConfig, use_ve: bool = True):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.ve_gate = nn.Parameter(torch.tensor(0.25)) if use_ve else None

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        ve: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        B, S, _ = x.shape
        q = self.wq(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if ve is not None and self.ve_gate is not None:
            v = v + self.ve_gate * ve.view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), pos_ids, cos_cache, sin_cache)
        k = apply_rope(self.k_norm(k), pos_ids, cos_cache, sin_cache)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        if self.n_rep > 1:
            k_rep = k.repeat_interleave(self.n_rep, dim=1)
            v_rep = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k, v

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        out = self.wo(out)
        return (out, present_kv) if use_cache else out


class ReLU2MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_up(x)).square())


class TransformerBlock(nn.Module):
    def __init__(self, cfg: PolisConfig, use_ve: bool = True):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = CausalPrefixAttention(cfg, use_ve=use_ve)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = ReLU2MLP(cfg.d_model, cfg.d_ff)

    def forward(self, x, pos_ids, cos_c, sin_c, attn_mask, ve=None, past_kv=None, use_cache=False):
        if use_cache:
            a_out, present = self.attn(self.n1(x), pos_ids, cos_c, sin_c, attn_mask, ve=ve, past_kv=past_kv, use_cache=True)
            x = x + a_out
            x = x + self.mlp(self.n2(x))
            return x, present
        x = x + self.attn(self.n1(x), pos_ids, cos_c, sin_c, attn_mask, ve=ve)
        x = x + self.mlp(self.n2(x))
        return x


class MTPHead(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.nh = RMSNorm(d_model)
        self.ne = RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.n_mlp = RMSNorm(d_model)
        self.mlp = ReLU2MLP(d_model, d_ff)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat([self.nh(h), self.ne(next_emb)], dim=-1))
        return x + self.mlp(self.n_mlp(x))


class PolisWeaveModel(nn.Module):
    def __init__(self, cfg: PolisConfig):
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        kv_dim = cfg.n_kv_heads * head_dim

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.ve_emb = nn.Embedding(cfg.vocab_size, kv_dim)
        self.x0_norm = RMSNorm(cfg.d_model)

        cos_c, sin_c = precompute_rope(cfg.max_seq_len + 64, head_dim, cfg.rope_theta)
        self.register_buffer("cos_cache", cos_c, persistent=False)
        self.register_buffer("sin_cache", sin_c, persistent=False)

        if cfg.n_loops == 1:
            self.blocks = nn.ModuleList([TransformerBlock(cfg, use_ve=(i < 2 or i >= cfg.n_layers - 2)) for i in range(cfg.n_layers)])
            self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layers,), 0.1))
            self.unet_lambdas = nn.Parameter(torch.zeros(cfg.n_layers // 2))
        else:
            self.prelude = nn.ModuleList([TransformerBlock(cfg, use_ve=(i == 0)) for i in range(cfg.n_prelude)])
            self.loop_blocks = nn.ModuleList([TransformerBlock(cfg, use_ve=False) for _ in range(cfg.n_loop_layers)])
            self.coda = nn.ModuleList([TransformerBlock(cfg, use_ve=(i == cfg.n_coda - 1)) for i in range(cfg.n_coda)])
            self.loop_inj = nn.Parameter(torch.tensor(0.25))
            self.loop_step_emb = nn.Parameter(torch.randn(cfg.n_loops, cfg.d_model) * 0.01)

        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.mtp_heads = nn.ModuleList(
            [MTPHead(cfg.d_model, cfg.d_ff // 2) for _ in range(max(0, cfg.mtp_depth - 1))]
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def softcap_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(self.norm_f(h), self.lm_head.weight)
        cap = self.cfg.softcap
        return cap * torch.tanh(logits.float() / cap)

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_kvs: Optional[List] = None,
        use_cache: bool = False,
    ):
        x0 = self.x0_norm(self.tok_emb(input_ids))
        ve = self.ve_emb(input_ids)
        x = x0
        new_kvs = [] if use_cache else None
        kv_idx = 0

        def run_blk(blk, x_in, use_ve_now):
            nonlocal kv_idx
            ve_t = ve if use_ve_now else None
            pkv = past_kvs[kv_idx] if (past_kvs is not None) else None
            kv_idx += 1
            if use_cache:
                x_out, nkv = blk(x_in, pos_ids, self.cos_cache, self.sin_cache, attn_mask, ve=ve_t, past_kv=pkv, use_cache=True)
                new_kvs.append(nkv)
                return x_out
            return blk(x_in, pos_ids, self.cos_cache, self.sin_cache, attn_mask, ve=ve_t)

        if self.cfg.n_loops == 1:
            skips = []
            half = self.cfg.n_layers // 2
            for i, blk in enumerate(self.blocks):
                if i < half:
                    skips.append(x)
                else:
                    x = x + self.unet_lambdas[i - half] * skips[self.cfg.n_layers - 1 - i]
                x = x + self.x0_lambdas[i] * x0
                x = run_blk(blk, x, (i < 2 or i >= self.cfg.n_layers - 2))
        else:
            for i, blk in enumerate(self.prelude):
                x = run_blk(blk, x, i == 0)
            x_pre = x
            for li in range(self.cfg.n_loops):
                x = x + self.loop_inj * x_pre + self.loop_step_emb[li]
                for blk in self.loop_blocks:
                    x = run_blk(blk, x, False)
            for i, blk in enumerate(self.coda):
                x = run_blk(blk, x, i == len(self.coda) - 1)

        return (x, new_kvs) if use_cache else x

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        is_cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_hidden(input_ids, pos_ids, attn_mask)
        B, S = input_ids.shape

        logits0 = self.softcap_logits(h[:, :-1, :])
        tgt0 = input_ids[:, 1:].long()
        valid0 = (doc_ids[:, :-1] >= 0) & (doc_ids[:, :-1] == doc_ids[:, 1:]) & (~is_cond[:, 1:])
        loss0 = F.cross_entropy(
            logits0.reshape(-1, logits0.size(-1)),
            torch.where(valid0, tgt0, -100).reshape(-1),
            ignore_index=-100,
        )

        mtp_loss = torch.zeros_like(loss0)
        if self.mtp_heads and S > 4:
            cur_h = h
            for k, head in enumerate(self.mtp_heads, start=1):
                shift = k + 1
                if S <= shift:
                    break
                h_slice = cur_h[:, :-shift, :]
                emb_slice = self.tok_emb(input_ids[:, k:-1])
                cur_h_next = head(h_slice, emb_slice)
                logits_k = self.softcap_logits(cur_h_next)
                tgt_k = input_ids[:, shift:].long()
                valid_k = (
                    (doc_ids[:, :-shift] >= 0)
                    & (doc_ids[:, :-shift] == doc_ids[:, shift:])
                    & (~is_cond[:, shift:])
                )
                lk = F.cross_entropy(
                    logits_k.reshape(-1, logits_k.size(-1)),
                    torch.where(valid_k, tgt_k, -100).reshape(-1),
                    ignore_index=-100,
                )
                mtp_loss = mtp_loss + lk
                cur_h = F.pad(cur_h_next, (0, 0, 0, shift))
            mtp_loss = mtp_loss / len(self.mtp_heads)

        return loss0 + 0.30 * mtp_loss, loss0.detach()
