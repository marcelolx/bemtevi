"""Phase 6 — Gate 6B Arm 1: Clean-Room Zipformer-Style Multi-Scale U-Net (`40ms -> 80ms -> 40ms`)
on `bemtevi v3` (`4x 40ms` stem + Full-RoPE + g6 + Hankel STU + TDT D={0..4}).

Exact 8-block parity with `6a_normuon_pe`:
  - Stem: `4x 40ms` 2-stage Conv stem (`T` frames, valid mask `lengths`).
  - Stage 1 (`40ms`, blocks 0, 1): 2 `FastConformerV3Block` at `40ms` (`max_seq_len=768`, folds with
    `half_width=62` -> `Conv1d(k=125)`, exact 5.0s receptive field). Save `h_skip = x`.
  - Downsample (`40ms -> 80ms`): Mask-safe depthwise `Conv1d(d, d, k=3, stride=2, padding=1, groups=d, bias=False)`
    + pointwise `QATLinear(d, d, bias=False)` + `RMSNorm(d)`. Zero-masks padded input frames BEFORE conv
    and padded output frames AFTER conv, exact `lengths_80 = (lengths + 1) // 2`.
  - Stage 2 (`80ms`, blocks 2, 3, 4, 5): 4 `FastConformerV3Block` at `80ms` (`max_seq_len=384`, folds with
    `half_width=31` -> `Conv1d(k=63)`, keeping physical receptive field exact 5.0s at 80ms while cutting
    middle-stage FLOPs in half and attention FLOPs by 4x!).
  - Upsample + Gated Skip (`80ms -> 40ms`): Mask-safe 2x `repeat_interleave(2, dim=1)[:, :T]` (zero-masked
    BEFORE projections/conv so odd/even lengths have exact 0.0 pad leak!) + `QATLinear(d, d, bias=False)`
    + depthwise `Conv1d(d, d, k=3, padding=1, groups=d, bias=False)` + `RMSNorm(d)`, fused with `h_skip`
    via learnable per-channel gate `h = (h_skip + sigmoid(up_gate) * h_up) * mask_40` (`up_gate` init 0.0).
  - Stage 3 (`40ms`, blocks 6, 7): 2 `FastConformerV3Block` at `40ms` (`max_seq_len=768`, folds to `k=125`).
  - Heads: Exact same `TDT (D={0..4})` + `0.3` Aux CTC at `40ms`.
"""

from __future__ import annotations

import copy
import hashlib
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import (
    RMSNorm,
    _length_mask,
    compute_unit_norm_hankel_filters,
)
from bemtevi.v2.model_v2 import BidirectionalHankelSTUV2, FoldedConformerConvV2, QATLinear
from bemtevi.v2.phase5_5d_models import (
    FastConformerV3ASR,
    FastConformerV3Block,
    V3Config,
    build_gate5d_config,
)


def build_v3_zipformer_unet_config(seed: int) -> V3Config:
    """Exact bemtevi v3 blueprint (`4x 40ms` + TDT D={0..4}) for Arm 1 `6b_zipformer_unet`."""
    cfg = build_gate5d_config("5d_anchor_v2", seed=seed)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.use_tdt = True
    cfg.tdt_durations = (0, 1, 2, 3, 4)
    cfg.grad_checkpoint = True
    return cfg


class FastConformerV3UNetASR(FastConformerV3ASR):
    """Clean-room Zipformer-style multi-scale U-Net (`40ms -> 80ms -> 40ms`) on `FastConformerV3ASR`."""

    def __init__(self, cfg: V3Config, max_seq_len_80ms: int = 384) -> None:
        super().__init__(cfg)
        assert cfg.stem_stride == 4, "Zipformer U-Net requires 4x (40ms) stem"
        assert cfg.n_layers == 8, f"Expected 8 blocks (2+4+2 U-Net), got {cfg.n_layers}"
        self.max_seq_len_80ms = int(max_seq_len_80ms)
        self.stage1_end = 2  # blocks [0, 1] at 40ms
        self.stage2_end = 6  # blocks [2, 3, 4, 5] at 80ms; [6, 7] at 40ms

        # Rebuild Stage 2 blocks [2, 3, 4, 5] with 80ms Hankel STU filters (max_seq_len=384 = 30.72s @ 80ms)
        stu_buffers_80 = (
            None
            if cfg.folded_k > 0
            else compute_unit_norm_hankel_filters(self.max_seq_len_80ms, cfg.stu_k)
        )
        folded_k_80 = (cfg.folded_k // 2) | 1 if cfg.folded_k > 0 else 0  # e.g. 125 -> 63
        for l_idx in range(self.stage1_end, self.stage2_end):
            self.blocks[l_idx] = FastConformerV3Block(
                dim=cfg.d_model,
                ffn_hidden=cfg.ffn_hidden,
                n_heads=cfg.n_heads,
                stu_buffers=stu_buffers_80,
                dropout=cfg.dropout,
                use_g6_attn_gate=cfg.use_g6_attn_gate,
                g6_init_bias=cfg.g6_init_bias,
                use_rope=True,
                swa_radius=0,
                swa_chunk_size=cfg.swa_chunk_size,
                use_direct_ag=cfg.use_direct_ag,
                folded_k=folded_k_80,
                folded_ag_bias=cfg.folded_ag_bias,
            )

        # Mask-safe 40ms -> 80ms downsample (depthwise-separable Conv1d(k=3, stride=2, pad=1) + QATLinear + RMSNorm)
        self.unet_down_dw = nn.Conv1d(
            cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1, groups=cfg.d_model, bias=False
        )
        self.unet_down_pw = QATLinear(cfg.d_model, cfg.d_model, bias=False, group_size=128)
        self.unet_down_norm = RMSNorm(cfg.d_model)

        # Mask-safe 80ms -> 40ms upsample + learnable per-channel gated skip
        self.unet_up_proj = QATLinear(cfg.d_model, cfg.d_model, bias=False, group_size=128)
        self.unet_up_dw = nn.Conv1d(
            cfg.d_model, cfg.d_model, kernel_size=3, stride=1, padding=1, groups=cfg.d_model, bias=False
        )
        self.unet_up_norm = RMSNorm(cfg.d_model)
        self.unet_up_gate = nn.Parameter(torch.zeros(cfg.d_model))

        # Re-run deterministic SHA-256 weight initialization across Stage 2 blocks and U-Net connectors
        self._init_unet_and_stage2_weights()

    def _init_unet_and_stage2_weights(self) -> None:
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        scaled_suffixes = (".ffn1.w_down.weight", ".ffn2.w_down.weight", ".mixer.pw_out.weight", ".attn.wo.weight")

        with torch.no_grad():
            for name, m in self.named_modules():
                is_stage2 = any(name.startswith(f"blocks.{i}.") or name == f"blocks.{i}" for i in range(self.stage1_end, self.stage2_end))
                is_unet = name.startswith("unet_")
                if not (is_stage2 or is_unet):
                    continue
                if isinstance(m, nn.Linear):
                    if name.endswith(".g_proj"):
                        m.weight.zero_()
                        if m.bias is not None:
                            m.bias.fill_(self.cfg.g6_init_bias)
                        continue
                    wname = f"{name}.weight"
                    std = 0.02 * (scale if any(wname.endswith(s) for s in scaled_suffixes) else 1.0)
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, nn.Conv1d):
                    fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                    gain = 1.0 if (name.endswith(".local_conv") or is_unet) else math.sqrt(2.0)
                    std = gain / math.sqrt(max(1, fan_in))
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, BidirectionalHankelSTUV2):
                    for pname in ("m_fwd_pos", "m_fwd_neg", "m_bwd_pos", "m_bwd_neg"):
                        p = getattr(m, pname)
                        z = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=_gen(f"{name}.{pname}"))
                        p.copy_((z * m.init_std.cpu()).to(p.dtype))
            self.unet_up_gate.zero_()

    def _downsample_40_to_80(
        self, x: torch.Tensor, mask_40: torch.Tensor, lens_40: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask-safe 2x temporal downsampling (40ms -> 80ms) with exact 0.0 pad leak."""
        mask_40_f = mask_40.unsqueeze(-1).to(x.dtype)
        # Strictly zero-mask padded frames BEFORE Conv1d(k=3, stride=2, pad=1)
        x_in = x * mask_40_f
        h = self.unet_down_dw(x_in.transpose(1, 2)).transpose(1, 2)  # (B, (T+1)//2, D)
        lens_80 = (lens_40 + 1) // 2
        mask_80 = _length_mask(lens_80, h.size(1))
        mask_80_f = mask_80.unsqueeze(-1).to(h.dtype)
        h = self.unet_down_norm(self.unet_down_pw(h)) * mask_80_f
        return h, lens_80, mask_80

    def _upsample_80_to_40_and_fuse(
        self,
        h_80: torch.Tensor,
        mask_80: torch.Tensor,
        h_skip: torch.Tensor,
        mask_40: torch.Tensor,
    ) -> torch.Tensor:
        """Mask-safe 2x upsampling (80ms -> 40ms) + gated skip fusion with exact 0.0 pad leak."""
        T_40 = h_skip.size(1)
        mask_80_f = mask_80.unsqueeze(-1).to(h_80.dtype)
        mask_40_f = mask_40.unsqueeze(-1).to(h_skip.dtype)

        # Ensure h_80 pads are zero, repeat_interleave to 2x, slice strictly to T_40,
        # and zero-mask odd-length trailing pad frame BEFORE Conv1d(k=3, pad=1)!
        h_up = (h_80 * mask_80_f).repeat_interleave(2, dim=1)[:, :T_40, :] * mask_40_f
        h_up = self.unet_up_proj(h_up) * mask_40_f
        h_up = self.unet_up_dw(h_up.transpose(1, 2)).transpose(1, 2)
        h_up = self.unet_up_norm(h_up) * mask_40_f

        gate = torch.sigmoid(self.unet_up_gate).view(1, 1, -1).to(h_skip.dtype)
        out = (h_skip + gate * h_up) * mask_40_f
        return out

    def encode_from_feats(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = feats * _length_mask(mel_lens, feats.size(1)).unsqueeze(-1).to(feats.dtype)
        x, enc_lens = self.stem(feats, mel_lens)
        mask_40 = _length_mask(enc_lens, x.size(1))
        mask_40_f = mask_40.unsqueeze(-1).to(x.dtype)

        # Stage 1 (40ms): blocks 0, 1
        for l_idx in range(0, self.stage1_end):
            blk = self.blocks[l_idx]
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, mask_40, use_reentrant=False)
            else:
                x = blk(x, mask_40)
        h_skip = x * mask_40_f

        # Downsample 40ms -> 80ms
        h_80, _, mask_80 = self._downsample_40_to_80(h_skip, mask_40, enc_lens)

        # Stage 2 (80ms): blocks 2, 3, 4, 5
        for l_idx in range(self.stage1_end, self.stage2_end):
            blk = self.blocks[l_idx]
            if self.cfg.grad_checkpoint and self.training:
                h_80 = checkpoint(blk, h_80, mask_80, use_reentrant=False)
            else:
                h_80 = blk(h_80, mask_80)

        # Upsample 80ms -> 40ms + gated skip
        x = self._upsample_80_to_40_and_fuse(h_80, mask_80, h_skip, mask_40)

        # Stage 3 (40ms): blocks 6, 7
        for l_idx in range(self.stage2_end, self.cfg.n_layers):
            blk = self.blocks[l_idx]
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, mask_40, use_reentrant=False)
            else:
                x = blk(x, mask_40)

        enc = self.enc_norm(x) * mask_40_f
        return enc, enc_lens, mask_40

    def fold_v3_for_export(
        self, half_width: int = 62, half_width_80: int = 31
    ) -> "FastConformerV3UNetASR":
        """Algebraically fold 40ms STU blocks -> Conv1d(k=125) and 80ms STU blocks -> Conv1d(k=63)."""
        m = copy.deepcopy(self).eval()
        m.set_qat(False, int4_engram=False)
        had_ag = bool(self.cfg.use_direct_ag)
        for l_idx, blk in enumerate(m.blocks):
            hw = half_width_80 if (self.stage1_end <= l_idx < self.stage2_end) else half_width
            blk.ffn1.fold_direct_ag_()
            blk.attn.fold_direct_ag_()
            if isinstance(blk.mixer, BidirectionalHankelSTUV2):
                blk.mixer = blk.mixer.fold_to_conv(half_width=hw)
            elif isinstance(blk.mixer, FoldedConformerConvV2):
                blk.mixer.fold_direct_ag_()
            blk.ffn2.fold_direct_ag_()
        m.cfg = copy.deepcopy(self.cfg)
        m.cfg.folded_k = 2 * half_width + 1 if self.cfg.folded_k == 0 else self.cfg.folded_k
        m.cfg.use_direct_ag = False
        m.cfg.folded_ag_bias = had_ag or self.cfg.folded_ag_bias
        return m
