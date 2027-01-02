"""Phase 6 — Gate 6C Track 6C.1 Arm 2: Cross-Track Transfer from Gate 6M —
Clean-Room `SVFormer` Early-Acoustic Shared-V Highway + Bidirectional `Canon-D` inside SwiGLU
built directly on `6b_sc_ctc`.

Architecture (strictly smaller active params AND smaller W4A8 MiB than `6b_sc_ctc`):
  1. `SVFormer` Shared-V Attention Highway:
       - Lower encoder blocks `l in {0, 1, 2, 3}` keep independent `wv` projections.
       - Block `l = 1` exports its low-distortion acoustic Value tensor `V_shared = V_1`
         (`(B, n_heads, T, head_dim)`, zeroed strictly on padded frames).
       - Upper encoder blocks `l in {4, 5, 6, 7}` REMOVE `wv` completely (`-262,144` params!)
         and attend directly over `V_shared = V_1`.
  2. Bidirectional `Canon-D` (`arXiv:2512.17351`) inside SwiGLU FFN:
       - Inside every block's `ffn1` and `ffn2` (after `w_gate(h)` projection, before `SiLU * up`),
         adds a zero-initialized bidirectional depthwise `Conv1d(ffn_hidden, ffn_hidden, k=3, padding=1,
         groups=ffn_hidden, bias=False)` residual:
           `g = (g * mask_f) + canon_d((g * mask_f).transpose(1, 2)).transpose(1, 2) * mask_f`
       - Strict `0.0` valid-frame pad leak even with non-zero `canon_d` weights!
       - Adds only `30,720` params across all 16 SwiGLU FFNs -> net `-231,424` params (`14.77M < 15.00M`)
         and smaller W4A8 footprint (`9.080 MiB < 9.154 MiB`) than `6b_sc_ctc`!
  3. Retains exact `6b_sc_ctc` `4x 40ms` stem, `SC-CTC` at layers `{2, 5}`, `TDT D={0..4}`,
     and exact `k=125` STU folding (`fold_v3_for_export(half_width=62)`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import RMSNorm, _length_mask, compute_unit_norm_hankel_filters
from bemtevi.v2.model_v2 import BidirectionalHankelSTUV2, FoldedConformerConvV2, SwiGLUFFNV2
from bemtevi.v2.phase5_5d_models import BidirectionalHybridAttentionV3, V3Config
from bemtevi.v2.phase6_6b_sc_ctc import FastConformerV3SCCTCASR, build_v3_sc_ctc_config


def build_v3_svformer_canon_config(seed: int) -> V3Config:
    """Exact `6b_sc_ctc` blueprint for Arm 2 `6c_svformer_canon`."""
    return build_v3_sc_ctc_config(seed=seed)


class SwiGLUFFNCanonD(SwiGLUFFNV2):
    """SwiGLU FFN with zero-initialized mask-safe Bidirectional `Canon-D` (`k=3`) on gate branch."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        dropout: float = 0.0,
        use_direct_ag: bool = False,
        in_bias: bool = False,
        canon_kernel: int = 3,
    ) -> None:
        super().__init__(dim, hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=in_bias)
        assert canon_kernel % 2 == 1
        self.canon_d = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=canon_kernel,
            padding=canon_kernel // 2,
            groups=hidden,
            bias=False,
        )
        with torch.no_grad():
            self.canon_d.weight.zero_()

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift
        g = self.w_gate(h) * mask_f
        g = g + self.canon_d(g.transpose(1, 2)).transpose(1, 2) * mask_f
        u = self.w_up(h)
        h_out = self.w_down(self.dropout(F.silu(g) * u))
        if self.use_direct_ag and self.ag_gate is not None:
            h_out = h_out * (1.0 + self.ag_gate)
        return h_out * mask_f


class BidirectionalSVFormerAttentionV3(BidirectionalHybridAttentionV3):
    """Bidirectional MHSA supporting `SVFormer` Shared-V Highway (`share_v=True` removes `wv`)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float = 0.0,
        use_g6_attn_gate: bool = True,
        g6_init_bias: float = 2.0,
        use_rope: bool = True,
        swa_radius: int = 0,
        swa_chunk_size: int = 32,
        use_direct_ag: bool = False,
        in_bias: bool = False,
        share_v: bool = False,
        export_v: bool = False,
    ) -> None:
        super().__init__(
            dim=dim,
            n_heads=n_heads,
            dropout=dropout,
            use_g6_attn_gate=use_g6_attn_gate,
            g6_init_bias=g6_init_bias,
            use_rope=use_rope,
            swa_radius=swa_radius,
            swa_chunk_size=swa_chunk_size,
            use_direct_ag=use_direct_ag,
            in_bias=in_bias,
        )
        self.share_v = bool(share_v)
        self.export_v = bool(export_v)
        assert not (self.share_v and self.export_v), "A layer cannot both remove wv and export V"
        if self.share_v:
            # Physically remove `wv` so upper blocks have zero v_proj params & zero v_proj FLOPs!
            self.wv = None  # type: ignore[assignment]

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        v_shared: torch.Tensor | None = None,
    ):
        B, T, D = x.shape
        h = self.norm(x)
        if self.use_direct_ag and self.ag_scale is not None:
            h = h * (1.0 + self.ag_scale) + self.ag_shift

        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.share_v:
            assert v_shared is not None, "SVFormer shared-V block requires v_shared tensor!"
            v = v_shared
        else:
            assert self.wv is not None
            v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v * valid_mask.view(B, 1, T, 1).to(v.dtype)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope and self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        if self.swa_radius > 0:
            y = self._sdpa_local_swa_chunked(q, k, v, valid_mask)
        else:
            attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
            attn_bias.masked_fill_(~valid_mask.view(B, 1, 1, T), float("-inf"))
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,
            )

        if self.use_g6_attn_gate and self.g_proj is not None:
            g = torch.sigmoid(self.g_proj(h)).transpose(1, 2).unsqueeze(-1)
            y = y * g

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.out_dropout(self.wo(y))
        if self.use_direct_ag and self.ag_gate is not None:
            y = y * (1.0 + self.ag_gate)
        out = y * valid_mask.unsqueeze(-1).to(y.dtype)
        if self.export_v:
            return out, v
        return out


class FastConformerV3SVFormerCanonBlock(nn.Module):
    """FastConformerV3 block with `SwiGLUFFNCanonD` and `BidirectionalSVFormerAttentionV3`."""

    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        n_heads: int,
        stu_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        dropout: float = 0.05,
        use_g6_attn_gate: bool = True,
        g6_init_bias: float = 2.0,
        use_rope: bool = True,
        swa_radius: int = 0,
        swa_chunk_size: int = 32,
        use_direct_ag: bool = False,
        folded_k: int = 0,
        folded_ag_bias: bool = False,
        share_v: bool = False,
        export_v: bool = False,
        canon_kernel: int = 3,
    ) -> None:
        super().__init__()
        self.share_v = bool(share_v)
        self.export_v = bool(export_v)
        self.ffn1 = SwiGLUFFNCanonD(
            dim,
            ffn_hidden,
            dropout=dropout,
            use_direct_ag=use_direct_ag,
            in_bias=folded_ag_bias,
            canon_kernel=canon_kernel,
        )
        self.attn = BidirectionalSVFormerAttentionV3(
            dim,
            n_heads,
            dropout=dropout,
            use_g6_attn_gate=use_g6_attn_gate,
            g6_init_bias=g6_init_bias,
            use_rope=use_rope,
            swa_radius=swa_radius,
            swa_chunk_size=swa_chunk_size,
            use_direct_ag=use_direct_ag,
            in_bias=folded_ag_bias,
            share_v=share_v,
            export_v=export_v,
        )
        if folded_k > 0:
            self.mixer: nn.Module = FoldedConformerConvV2(
                dim, kernel_size=folded_k, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias
            )
        else:
            assert stu_buffers is not None
            phi_pos, phi_neg, sigma_scale = stu_buffers
            self.mixer = BidirectionalHankelSTUV2(
                dim, phi_pos, phi_neg, sigma_scale, local_kernel=3, dropout=dropout, use_direct_ag=use_direct_ag
            )
        self.ffn2 = SwiGLUFFNCanonD(
            dim,
            ffn_hidden,
            dropout=dropout,
            use_direct_ag=use_direct_ag,
            in_bias=folded_ag_bias,
            canon_kernel=canon_kernel,
        )
        self.final_norm = RMSNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        v_shared: torch.Tensor | None = None,
    ):
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + 0.5 * self.ffn1(x, valid_mask)
        if self.export_v:
            a_out, v_exp = self.attn(x, valid_mask)
            x = x + a_out
        else:
            x = x + self.attn(x, valid_mask, v_shared=v_shared)
            v_exp = None
        x = x + self.mixer(x, valid_mask)
        x = x + 0.5 * self.ffn2(x, valid_mask)
        x = self.final_norm(x) * mask_f
        if self.export_v:
            return x, v_exp
        return x


class FastConformerV3SVFormerCanonASR(FastConformerV3SCCTCASR):
    """`6b_sc_ctc` + `SVFormer` Shared-V Highway (`V_l = V_1` for `l in 4..7`) + Bidirectional `Canon-D`."""

    def __init__(
        self,
        cfg: V3Config,
        sc_layers: tuple[int, ...] = (2, 5),
        sv_source_layer: int = 1,
        sv_shared_layers: tuple[int, ...] = (4, 5, 6, 7),
        canon_kernel: int = 3,
    ) -> None:
        super().__init__(cfg, sc_layers=sc_layers)
        self.sv_source_layer = int(sv_source_layer)
        self.sv_shared_layers = tuple(int(l) for l in sv_shared_layers)
        self.canon_kernel = int(canon_kernel)

        stu_buffers = None if cfg.folded_k > 0 else compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)
        new_blocks = []
        for l_idx in range(cfg.n_layers):
            if cfg.attn_arch == "full_rope":
                use_rope = True
                swa_r = 0
            elif cfg.attn_arch == "hybrid_swa_nope":
                is_global = l_idx in cfg.global_layers
                use_rope = not is_global
                swa_r = 0 if is_global else int(cfg.swa_radius)
            else:
                raise ValueError(f"Unknown attn_arch={cfg.attn_arch}")
            new_blocks.append(
                FastConformerV3SVFormerCanonBlock(
                    dim=cfg.d_model,
                    ffn_hidden=cfg.ffn_hidden,
                    n_heads=cfg.n_heads,
                    stu_buffers=stu_buffers,
                    dropout=cfg.dropout,
                    use_g6_attn_gate=cfg.use_g6_attn_gate,
                    g6_init_bias=cfg.g6_init_bias,
                    use_rope=use_rope,
                    swa_radius=swa_r,
                    swa_chunk_size=cfg.swa_chunk_size,
                    use_direct_ag=cfg.use_direct_ag,
                    folded_k=cfg.folded_k,
                    folded_ag_bias=cfg.folded_ag_bias,
                    share_v=(l_idx in self.sv_shared_layers),
                    export_v=(l_idx == self.sv_source_layer),
                    canon_kernel=self.canon_kernel,
                )
            )
        self.blocks = nn.ModuleList(new_blocks)
        # Re-run exact SHA-256 init on all weights, then re-zero sc_projs and canon_d!
        self._init_weights()
        self._init_sc_ctc_weights()
        with torch.no_grad():
            for blk in self.blocks:
                blk.ffn1.canon_d.weight.zero_()
                blk.ffn2.canon_d.weight.zero_()

    def encode_from_feats_with_sc(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Run SVFormer + Canon-D + SC-CTC encoder returning `(enc, enc_lens, valid_mask, inter_ctc_logits)`."""
        feats = feats * _length_mask(mel_lens, feats.size(1)).unsqueeze(-1).to(feats.dtype)
        x, enc_lens = self.stem(feats, mel_lens)
        valid_mask = _length_mask(enc_lens, x.size(1))
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        inter_logits: list[torch.Tensor] = []
        v_shared: torch.Tensor | None = None

        for l_idx, blk in enumerate(self.blocks):
            if l_idx == self.sv_source_layer:
                if self.cfg.grad_checkpoint and self.training:
                    x, v_shared = checkpoint(blk, x, valid_mask, use_reentrant=False)
                else:
                    x, v_shared = blk(x, valid_mask)
            elif l_idx in self.sv_shared_layers:
                assert v_shared is not None
                if self.cfg.grad_checkpoint and self.training:
                    x = checkpoint(blk, x, valid_mask, v_shared, use_reentrant=False)
                else:
                    x = blk(x, valid_mask, v_shared)
            else:
                if self.cfg.grad_checkpoint and self.training:
                    x = checkpoint(blk, x, valid_mask, use_reentrant=False)
                else:
                    x = blk(x, valid_mask)

            if l_idx in self.sc_layers:
                key = str(l_idx)
                logits_l = self.ctc_head(self.sc_norms[key](x))
                inter_logits.append(logits_l)
                probs_l = F.softmax(logits_l.float(), dim=-1).to(x.dtype)
                x = (x + self.sc_projs[key](probs_l)) * mask_f

        enc = self.enc_norm(x) * mask_f
        return enc, enc_lens, valid_mask, inter_logits
