"""Phase 6 — Gate 6D Track 6D.1 Arm 1: Clean-Room Iso-Param `E-Branchformer` (`arXiv:2210.00077`)
Parallel `Attn || Hankel-STU` + Mask-Safe Depthwise Merge on `6c_stateless_hainan`.

Architecture:
  - Built directly on audited Gate 6C champion `6c_stateless_hainan` (`4x 40ms` stem + 8 blocks +
    `SC-CTC` at layers `{2, 5}` + Stateless `Conv1d(k=2)` `d_pred=384` + `HAINAN` `20%` masking +
    `TDT D={0..4}`).
  - Replaces sequential `FastConformerV3Block` (`ffn1 -> attn -> mixer -> ffn2`) with
    **E-Branchformer** parallel branches:
      1. `x = x + 0.5 * ffn1(x, valid_mask)`
      2. Parallel on the EXACT same `x`:
           `h_attn = attn(x, valid_mask)`   (Full-RoPE + QK-Norm + g6, internal `RMSNorm`)
           `h_stu  = mixer(x, valid_mask)`  (Bidir Unit-Norm Hankel STU -> folded `k=125`, internal `RMSNorm`)
      3. Concat + Mask-Safe Depthwise Merge:
           `h_cat = cat([h_attn, h_stu], dim=-1) * mask_f`                         `(B, T, 2d=512)`
           `h_mix = h_cat + dw_conv_k3(h_cat.T).T * mask_f`                        `(B, T, 512)`
           `x     = x + dropout(merge_proj(h_mix)) * mask_f`                       `QATLinear(512->256, gs=128)`
      4. `x = x + 0.5 * ffn2(x, valid_mask)`
      5. `return final_norm(x) * mask_f`
  - Iso-param & 100% block-128 W4A8 alignment:
      * `ffn1_hidden_per_layer = (512, 512, 512, 512, 512, 512, 512, 512)`
      * `ffn2_hidden_per_layer = (512, 512, 512, 512, 640, 640, 640, 640)`
      * Active params: `14,732,069` vs `6c_stateless_hainan` `14,850,853` (`-0.80%`, strictly within `±1.5%`!),
        and EVERY `QATLinear` has `in_features % 128 == 0` for exact PyTorch/ORT `MatMulNBits` parity!
"""

from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn

from bemtevi.train.blocks import RMSNorm, compute_unit_norm_hankel_filters
from bemtevi.v2.model_v2 import (
    BidirectionalHankelSTUV2,
    FoldedConformerConvV2,
    QATLinear,
    SwiGLUFFNV2,
)
from bemtevi.v2.phase5_5d_models import BidirectionalHybridAttentionV3, V3Config
from bemtevi.v2.phase6_6c_stateless_hainan import (
    FastConformerV3StatelessHainanASR,
    build_v3_stateless_hainan_config,
)

DEFAULT_EBRANCH_FFN1: tuple[int, ...] = (512, 512, 512, 512, 512, 512, 512, 512)
DEFAULT_EBRANCH_FFN2: tuple[int, ...] = (512, 512, 512, 512, 640, 640, 640, 640)


def build_v3_ebranchformer_config(seed: int) -> V3Config:
    """Exact `6c_stateless_hainan` base config for `6d_ebranchformer`."""
    return build_v3_stateless_hainan_config(seed=seed)


class EBranchformerV3Block(nn.Module):
    """Clean-room E-Branchformer block: Parallel `Full-RoPE+g6 Attn || Bidir Hankel-STU` + Depthwise Merge."""

    def __init__(
        self,
        dim: int,
        ffn1_hidden: int,
        ffn2_hidden: int,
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
        merge_kernel: int = 3,
    ) -> None:
        super().__init__()
        assert merge_kernel % 2 == 1
        assert (2 * dim) % 128 == 0, f"2*dim={2*dim} must be divisible by 128 for W4A8 QATLinear"
        assert ffn1_hidden % 128 == 0 and ffn2_hidden % 128 == 0

        self.ffn1 = SwiGLUFFNV2(dim, ffn1_hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias)
        self.attn = BidirectionalHybridAttentionV3(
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

        self.merge_conv = nn.Conv1d(
            2 * dim,
            2 * dim,
            kernel_size=merge_kernel,
            padding=merge_kernel // 2,
            groups=2 * dim,
            bias=False,
        )
        self.merge_dropout = nn.Dropout(dropout)
        self.merge_proj = QATLinear(2 * dim, dim, bias=False, group_size=128)

        self.ffn2 = SwiGLUFFNV2(dim, ffn2_hidden, dropout=dropout, use_direct_ag=use_direct_ag, in_bias=folded_ag_bias)
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + 0.5 * self.ffn1(x, valid_mask)

        # Parallel Global Attention || Local Bidirectional Hankel-STU on identical residual stream `x`
        h_attn = self.attn(x, valid_mask)
        h_stu = self.mixer(x, valid_mask)

        # Mask-zero strictly BEFORE and AFTER k=3 depthwise merge conv so valid-frame pad leak == 0.0!
        h_cat = torch.cat([h_attn, h_stu], dim=-1) * mask_f
        h_conv = self.merge_conv(h_cat.transpose(1, 2)).transpose(1, 2) * mask_f
        h_mix = h_cat + h_conv
        x = x + self.merge_dropout(self.merge_proj(h_mix)) * mask_f

        x = x + 0.5 * self.ffn2(x, valid_mask)
        return self.final_norm(x) * mask_f


class FastConformerV3EBranchformerASR(FastConformerV3StatelessHainanASR):
    """Iso-param E-Branchformer (`Attn || Hankel-STU`) + `SC-CTC` + Stateless `Conv1d(k=2)` `HAINAN-TDT`."""

    def __init__(
        self,
        cfg: V3Config,
        sc_layers: tuple[int, ...] = (2, 5),
        hainan_mask_prob: float = 0.20,
        ffn1_hidden_per_layer: tuple[int, ...] = DEFAULT_EBRANCH_FFN1,
        ffn2_hidden_per_layer: tuple[int, ...] = DEFAULT_EBRANCH_FFN2,
        merge_kernel: int = 3,
    ) -> None:
        super().__init__(cfg, sc_layers=sc_layers, hainan_mask_prob=hainan_mask_prob)
        assert len(ffn1_hidden_per_layer) == cfg.n_layers
        assert len(ffn2_hidden_per_layer) == cfg.n_layers
        self.ffn1_hidden_per_layer = tuple(int(v) for v in ffn1_hidden_per_layer)
        self.ffn2_hidden_per_layer = tuple(int(v) for v in ffn2_hidden_per_layer)
        self.merge_kernel = int(merge_kernel)

        stu_buffers = None if cfg.folded_k > 0 else compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)
        blocks = []
        for l_idx in range(cfg.n_layers):
            blocks.append(
                EBranchformerV3Block(
                    dim=cfg.d_model,
                    ffn1_hidden=self.ffn1_hidden_per_layer[l_idx],
                    ffn2_hidden=self.ffn2_hidden_per_layer[l_idx],
                    n_heads=cfg.n_heads,
                    stu_buffers=stu_buffers,
                    dropout=cfg.dropout,
                    use_g6_attn_gate=cfg.use_g6_attn_gate,
                    g6_init_bias=cfg.g6_init_bias,
                    use_rope=True,
                    swa_radius=0,
                    swa_chunk_size=cfg.swa_chunk_size,
                    use_direct_ag=cfg.use_direct_ag,
                    folded_k=cfg.folded_k,
                    folded_ag_bias=cfg.folded_ag_bias,
                    merge_kernel=self.merge_kernel,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self._init_ebranchformer_blocks()

    def _init_ebranchformer_blocks(self) -> None:
        """Deterministic SHA-256 initialization for E-Branchformer encoder blocks."""
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(
                hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8],
                "little",
            )
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        scaled_suffixes = (
            ".ffn1.w_down.weight",
            ".ffn2.w_down.weight",
            ".mixer.pw_out.weight",
            ".attn.wo.weight",
            ".merge_proj.weight",
        )

        with torch.no_grad():
            for sub_name, m in self.blocks.named_modules():
                full_name = f"blocks.{sub_name}" if sub_name else "blocks"
                if isinstance(m, nn.Linear):
                    if full_name.endswith(".g_proj"):
                        m.weight.zero_()
                        if m.bias is not None:
                            m.bias.fill_(self.cfg.g6_init_bias)
                        continue
                    wname = f"{full_name}.weight"
                    std = 0.02 * (scale if any(wname.endswith(s) for s in scaled_suffixes) else 1.0)
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, nn.Conv1d):
                    fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                    gain = 1.0 if (full_name.endswith(".local_conv") or full_name.endswith(".merge_conv")) else math.sqrt(2.0)
                    std = gain / math.sqrt(max(1, fan_in))
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(
                        0.0, std, generator=_gen(f"{full_name}.weight")
                    )
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, BidirectionalHankelSTUV2):
                    for pname in ("m_fwd_pos", "m_fwd_neg", "m_bwd_pos", "m_bwd_neg"):
                        p = getattr(m, pname)
                        z = torch.empty(p.shape, dtype=torch.float32).normal_(
                            0.0, 1.0, generator=_gen(f"{full_name}.{pname}")
                        )
                        p.copy_((z * m.init_std.cpu()).to(p.dtype))
