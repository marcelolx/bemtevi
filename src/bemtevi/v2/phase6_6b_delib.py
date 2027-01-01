"""Phase 6 — Gate 6B Track 6B.2: Compact Edge-Ready Audio-Conditioned Cross-Attention Deliberation
Rescorer (`Delib-K8`) & Exact-Capacity Text-Only Control (`Delib-TextOnly`).

Architecture (`~2.56M` params / `~1.82 MiB` W4A8 for `6b_delib_audio`; `~1.90M` params for `6b_delib_textonly`):
  - Frozen `stage3_rl.pt` encoder output `H_enc` `(B, T_enc, 512)` -> projected ONCE per clip via
    `enc_proj: QATLinear(512, 256, bias=False)` + `enc_norm: RMSNorm(256)` so all `K=8` beams share
    the projected audio keys/values!
  - 2-layer causal Transformer (`d_model=256`, `n_heads=4`, RoPE causal self-attention with QK-RMSNorm,
    Cross-Attention to projected `H_enc` with exact valid-frame key padding mask, SwiGLU FFN `ffn=640`,
    RMSNorm, weight-tied `1,536`-vocab token embedding + LM head).
  - Exact matched Text-Only Control (`use_audio=False`): identical 2-layer causal Transformer with
    `enc_proj` and Cross-Attention removed.
  - Full `bemtevi` W4A8 fake-quant support (`QATLinear` block-128 symmetric INT4 weight + A8 activation STE,
    plus W4A8 fake-quant on weight-tied `lm_head` projection).
"""

from __future__ import annotations

import hashlib
import math
import platform
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemtevi.train.blocks import RMSNorm, _length_mask
from bemtevi.v2.model_v2 import (
    DynamicRotaryEmbedding,
    QATLinear,
    fake_quant_a8_block128_ste,
    fake_quant_wn_g128_ste,
)


@dataclass
class DelibConfig:
    vocab_size: int = 1536
    enc_dim: int = 512
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 4
    ffn_hidden: int = 640
    dropout: float = 0.05
    use_audio: bool = True
    bos_id: int = 2
    eos_id: int = 3
    pad_id: int = 0
    init_seed: int = 42


class CausalSelfAttentionDelib(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm = RMSNorm(dim)
        self.wq = QATLinear(dim, dim, bias=False, group_size=128)
        self.wk = QATLinear(dim, dim, bias=False, group_size=128)
        self.wv = QATLinear(dim, dim, bias=False, group_size=128)
        self.wo = QATLinear(dim, dim, bias=False, group_size=128)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = DynamicRotaryEmbedding(self.head_dim)
        self.attn_dropout = float(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, U, D = x.shape
        h = self.norm(x)
        q = self.wq(h).view(B, U, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, U, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, U, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, U, D)
        return self.out_dropout(self.wo(y))


class AudioCrossAttentionDelib(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm = RMSNorm(dim)
        self.wq = QATLinear(dim, dim, bias=False, group_size=128)
        self.wk = QATLinear(dim, dim, bias=False, group_size=128)
        self.wv = QATLinear(dim, dim, bias=False, group_size=128)
        self.wo = QATLinear(dim, dim, bias=False, group_size=128)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_dropout = float(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def project_kv(self, enc_proj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project audio keys & values once per clip so K=8 beams reuse them."""
        B, T_enc, _ = enc_proj.shape
        k = self.wk(enc_proj).view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(enc_proj).view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        enc_proj: torch.Tensor | None = None,
        enc_valid_mask: torch.Tensor | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, U, D = x.shape
        h = self.norm(x)
        q = self.wq(h).view(B, U, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if cached_kv is not None:
            k, v = cached_kv
            if k.size(0) == 1 and B > 1:
                k = k.expand(B, -1, -1, -1)
                v = v.expand(B, -1, -1, -1)
        else:
            assert enc_proj is not None
            k, v = self.project_kv(enc_proj)

        attn_bias: torch.Tensor | None = None
        if enc_valid_mask is not None:
            T_enc = k.size(2)
            # (B_m, 1, 1, T_enc) broadcast across heads & decoder positions
            vm = enc_valid_mask.view(enc_valid_mask.size(0), 1, 1, T_enc)
            if vm.size(0) == 1 and B > 1:
                vm = vm.expand(B, -1, -1, -1)
            attn_bias = torch.zeros((B, 1, 1, T_enc), device=x.device, dtype=q.dtype)
            attn_bias.masked_fill_(~vm, float("-inf"))

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, U, D)
        return self.out_dropout(self.wo(y))


class SwiGLUFFNDelib(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate = QATLinear(dim, hidden, bias=False, group_size=128)
        self.w_up = QATLinear(dim, hidden, bias=False, group_size=128)
        self.w_down = QATLinear(hidden, dim, bias=False, group_size=128)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        return self.w_down(self.dropout(h))


class DeliberationBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, use_audio: bool, dropout: float = 0.05) -> None:
        super().__init__()
        self.use_audio = bool(use_audio)
        self.self_attn = CausalSelfAttentionDelib(dim, n_heads, dropout=dropout)
        self.cross_attn = AudioCrossAttentionDelib(dim, n_heads, dropout=dropout) if self.use_audio else None
        self.ffn = SwiGLUFFNDelib(dim, ffn_hidden, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_proj: torch.Tensor | None = None,
        enc_valid_mask: torch.Tensor | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(x)
        if self.use_audio and self.cross_attn is not None:
            x = x + self.cross_attn(x, enc_proj=enc_proj, enc_valid_mask=enc_valid_mask, cached_kv=cached_kv)
        x = x + self.ffn(x)
        return x


class DeliberationRescorer(nn.Module):
    """Compact 2-layer causal Transformer rescorer (with optional Cross-Attention to frozen `H_enc`)."""

    def __init__(self, cfg: DelibConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_audio = bool(cfg.use_audio)
        self.lm_head_qat_active = False
        self.lm_head_bits = 4

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        if self.use_audio:
            self.enc_proj = QATLinear(cfg.enc_dim, cfg.d_model, bias=False, group_size=128)
            self.enc_norm = RMSNorm(cfg.d_model)
        else:
            self.enc_proj = None
            self.enc_norm = None

        self.blocks = nn.ModuleList(
            [
                DeliberationBlock(
                    dim=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_hidden=cfg.ffn_hidden,
                    use_audio=cfg.use_audio,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        scaled_suffixes = (".wo.weight", ".w_down.weight")
        with torch.no_grad():
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear):
                    wname = f"{name}.weight"
                    std = 0.02 * (scale if any(wname.endswith(s) for s in scaled_suffixes) else 1.0)
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, nn.Embedding):
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))

    def set_qat(self, active: bool, default_bits: int = 4) -> None:
        for _, m in self.named_modules():
            if isinstance(m, QATLinear):
                m.qat_active = bool(active)
                m.bits = int(default_bits)
        self.lm_head_qat_active = bool(active)
        self.lm_head_bits = int(default_bits)

    def project_audio_once(
        self, h_enc: torch.Tensor, enc_lens: torch.Tensor | None = None
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]] | None, torch.Tensor | None]:
        """Project `H_enc` `(B, T_enc, 512)` -> per-layer `(K, V)` cache ONCE per clip."""
        if not self.use_audio:
            return None, None
        assert self.enc_proj is not None and self.enc_norm is not None
        T_enc = h_enc.size(1)
        valid_mask = _length_mask(enc_lens, T_enc) if enc_lens is not None else None
        ep = self.enc_norm(self.enc_proj(h_enc))
        if valid_mask is not None:
            ep = ep * valid_mask.unsqueeze(-1).to(ep.dtype)
        kv_list = []
        for blk in self.blocks:
            assert blk.cross_attn is not None
            kv_list.append(blk.cross_attn.project_kv(ep))
        return kv_list, valid_mask

    def _lm_head(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head_qat_active:
            hq = fake_quant_a8_block128_ste(h, group_size=128)
            wq = fake_quant_wn_g128_ste(self.tok_emb.weight, bits=self.lm_head_bits, group_size=128)
            return F.linear(hq, wq, None)
        return F.linear(h, self.tok_emb.weight, None)

    def forward(
        self,
        tok_in: torch.Tensor,
        h_enc: torch.Tensor | None = None,
        enc_lens: torch.Tensor | None = None,
        cached_kv_list: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        enc_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return next-token logits `(B, U, V)` for causal input `tok_in` `(B, U)`."""
        x = self.emb_dropout(self.tok_emb(tok_in))
        ep: torch.Tensor | None = None
        vm = enc_valid_mask
        if self.use_audio and cached_kv_list is None:
            assert h_enc is not None and self.enc_proj is not None and self.enc_norm is not None
            T_enc = h_enc.size(1)
            vm = _length_mask(enc_lens, T_enc) if enc_lens is not None else None
            ep = self.enc_norm(self.enc_proj(h_enc))
            if vm is not None:
                ep = ep * vm.unsqueeze(-1).to(ep.dtype)

        for l_idx, blk in enumerate(self.blocks):
            ckv = cached_kv_list[l_idx] if (cached_kv_list is not None) else None
            x = blk(x, enc_proj=ep, enc_valid_mask=vm, cached_kv=ckv)

        h = self.final_norm(x)
        return self._lm_head(h)

    def score_beam_token_lists(
        self,
        beam_tok_lists: list[list[int]],
        h_enc_single: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score `K` candidate token lists for ONE clip, returning exact summed log-prob (incl. EOS) `(K,)`.

        Shares a single projection of `h_enc_single` `(1, T_enc, 512)` across all `K` beams!
        Works cleanly in both `no_grad()` inference and differentiable Stage B MWER training.
        """
        K = len(beam_tok_lists)
        assert K >= 1
        device = self.tok_emb.weight.device
        bos = self.cfg.bos_id
        eos = self.cfg.eos_id
        pad = self.cfg.pad_id

        lens = [len(t) + 1 for t in beam_tok_lists]  # target length including EOS
        max_len = max(lens)
        tok_in = torch.full((K, max_len), pad, dtype=torch.long, device=device)
        tok_tgt = torch.full((K, max_len), -100, dtype=torch.long, device=device)
        for k_i, toks in enumerate(beam_tok_lists):
            L = len(toks)
            tok_in[k_i, 0] = bos
            if L > 0:
                t_tensor = torch.tensor(toks, dtype=torch.long, device=device)
                tok_in[k_i, 1 : L + 1] = t_tensor
                tok_tgt[k_i, :L] = t_tensor
            tok_tgt[k_i, L] = eos

        cached_kv, vm = (None, None)
        if self.use_audio:
            assert h_enc_single is not None
            if h_enc_single.ndim == 2:
                h_enc_single = h_enc_single.unsqueeze(0)
            cached_kv, vm = self.project_audio_once(h_enc_single, enc_lens=None)

        logits = self.forward(tok_in, cached_kv_list=cached_kv, enc_valid_mask=vm)  # (K, max_len, V)
        logp = F.log_softmax(logits.float(), dim=-1)
        valid_tgt = tok_tgt >= 0
        safe_tgt = tok_tgt.clamp_min(0)
        tok_lp = logp.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
        beam_scores = (tok_lp * valid_tgt.float()).sum(dim=-1)  # (K,)
        return beam_scores

    def split_optimizer_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Route 2D block weights to NorMuon+PE and embeddings/norms/enc_proj to AdamW."""
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("blocks.") and name.endswith(".weight") and p.ndim == 2 and ".norm" not in name:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params

    def count_params_and_bytes(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        qat_w4_bytes = 0
        fp16_other_bytes = 0
        qat_ids: set[int] = set()
        for _, mod in self.named_modules():
            if isinstance(mod, QATLinear):
                out_f, in_f = mod.weight.shape
                gs = mod.group_size
                if in_f % gs == 0:
                    qat_ids.add(id(mod.weight))
                    n_blocks = out_f * (in_f // gs)
                    qat_w4_bytes += (out_f * in_f) // 2 + n_blocks * 2
        for name, p in self.named_parameters():
            if id(p) in qat_ids:
                continue
            # Conservative bemtevi accounting: tied tok_emb + RMSNorm stored in FP16
            fp16_other_bytes += p.numel() * 2

        total_bytes_fp16_emb = qat_w4_bytes + fp16_other_bytes
        # Also compute all-W4 size if tied embedding/lm_head is W4-packed
        emb_out, emb_in = self.tok_emb.weight.shape
        emb_w4 = (emb_out * emb_in) // 2 + emb_out * (emb_in // 128) * 2
        total_bytes_all_w4 = qat_w4_bytes + (fp16_other_bytes - self.tok_emb.weight.numel() * 2) + emb_w4

        return {
            "total_params": total_params,
            "use_audio": self.use_audio,
            "deployed_w4a8_fp16emb_bytes": total_bytes_fp16_emb,
            "deployed_w4a8_mib": round(total_bytes_fp16_emb / (1024**2), 3),
            "deployed_all_w4_mib": round(total_bytes_all_w4 / (1024**2), 3),
        }


@torch.no_grad()
def benchmark_cpu_rescore_latency(
    model_cpu: DeliberationRescorer,
    clip_beam_tok_lists: list[list[list[int]]],
    clip_h_encs: list[torch.Tensor] | None,
    n_clips: int = 50,
    warmup_clips: int = 3,
    num_threads: int = 4,
) -> dict:
    """Measure real B=1 CPU latency (ms/clip) to score K=8 beams given precomputed H_enc."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    model_cpu.eval()
    n_use = min(int(n_clips), len(clip_beam_tok_lists))
    n_warm = min(int(warmup_clips), n_use)

    for i in range(n_warm):
        he = clip_h_encs[i] if (model_cpu.use_audio and clip_h_encs is not None) else None
        _ = model_cpu.score_beam_token_lists(clip_beam_tok_lists[i], h_enc_single=he)

    ms_list: list[float] = []
    for i in range(n_use):
        he = clip_h_encs[i] if (model_cpu.use_audio and clip_h_encs is not None) else None
        t0 = time.perf_counter()
        _ = model_cpu.score_beam_token_lists(clip_beam_tok_lists[i], h_enc_single=he)
        t1 = time.perf_counter()
        ms_list.append((t1 - t0) * 1000.0)

    torch.set_num_threads(prev_threads)
    return {
        "n_clips": n_use,
        "warmup_clips": n_warm,
        "num_threads": int(num_threads),
        "cpu_model": platform.processor(),
        "mean_ms_per_clip": round(float(sum(ms_list) / max(1, n_use)), 3),
        "median_ms_per_clip": round(float(statistics.median(ms_list)), 3),
        "p95_ms_per_clip": round(float(sorted(ms_list)[int(0.95 * (n_use - 1))]), 3),
    }
