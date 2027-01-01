"""Phase 6 — Gate 6B Arm 2: Clean-Room Self-Conditioned Intermediate CTC (`SC-CTC`, Nozaki & Komatsu 2021)
on `bemtevi v3` (`4x 40ms` stem + Full-RoPE + g6 + Hankel STU + TDT D={0..4}).

Design invariants:
  1. Subclasses `FastConformerV3ASR` and adds SC-CTC modules strictly AFTER `super().__init__(cfg)` so
     all shared weights have bit-identical SHA-256 initialization vs `6a_normuon_pe`.
  2. After encoder block `l in {2, 5}` (0-indexed, after 3rd and 6th blocks):
       - RMSNorm + weight-tied `self.ctc_head` -> `logits_l` `(B, T, V)` (zero extra vocab classifier params!).
       - `probs_l = softmax(logits_l, dim=-1)`.
       - Zero-initialized `sc_proj_l = QATLinear(V, d, bias=False, group_size=128)` projected back into the
         residual stream: `x = (x + sc_proj_l(probs_l)) * mask_f`.
  3. At step 0 (`sc_proj_l.weight == 0`), forward output is BIT-IDENTICAL (`max_abs_diff == 0.0`) to
     `6a_normuon_pe`!
  4. Strict `0.0` pad leak on padded frames, full `QATLinear` W4A8 coverage (`1536 % 128 == 0`), and
     ONNX-compatible STU folding (`k=125`).
  5. Training loss: `L_total = L_tdt + 0.20 * L_ctc(final) + 0.10 * L_ctc(l=2) + 0.10 * L_ctc(l=5)`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import RMSNorm, _length_mask
from bemtevi.v2.model_v2 import QATLinear
from bemtevi.v2.phase5_5d_models import FastConformerV3ASR, V3Config, build_gate5d_config


def build_v3_sc_ctc_config(seed: int) -> V3Config:
    """Exact bemtevi v3 blueprint (`4x 40ms` + TDT D={0..4}) for Arm 2 `6b_sc_ctc`."""
    cfg = build_gate5d_config("5d_anchor_v2", seed=seed)
    cfg.stem_stride = 4
    cfg.max_seq_len = 768
    cfg.use_tdt = True
    cfg.tdt_durations = (0, 1, 2, 3, 4)
    cfg.grad_checkpoint = True
    return cfg


class FastConformerV3SCCTCASR(FastConformerV3ASR):
    """Clean-room Self-Conditioned Intermediate CTC (`l in {2, 5}`) on `FastConformerV3ASR`."""

    def __init__(
        self,
        cfg: V3Config,
        sc_layers: tuple[int, ...] = (2, 5),
    ) -> None:
        super().__init__(cfg)
        self.sc_layers = tuple(int(l) for l in sc_layers)
        for l_idx in self.sc_layers:
            assert 0 <= l_idx < cfg.n_layers - 1, f"Invalid sc_layer {l_idx} for n_layers={cfg.n_layers}"

        self.sc_norms = nn.ModuleDict({str(l): RMSNorm(cfg.d_model) for l in self.sc_layers})
        self.sc_projs = nn.ModuleDict(
            {
                str(l): QATLinear(cfg.vocab_size, cfg.d_model, bias=False, group_size=128)
                for l in self.sc_layers
            }
        )
        self._init_sc_ctc_weights()

    def _init_sc_ctc_weights(self) -> None:
        """Zero-initialize `sc_proj` weights for exact step-0 bit-identical parity with `6a_normuon_pe`."""
        with torch.no_grad():
            for l in self.sc_layers:
                self.sc_projs[str(l)].weight.zero_()

    def encode_from_feats_with_sc(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Run encoder returning `(enc, enc_lens, valid_mask, inter_ctc_logits)`."""
        feats = feats * _length_mask(mel_lens, feats.size(1)).unsqueeze(-1).to(feats.dtype)
        x, enc_lens = self.stem(feats, mel_lens)
        valid_mask = _length_mask(enc_lens, x.size(1))
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        inter_logits: list[torch.Tensor] = []

        for l_idx, blk in enumerate(self.blocks):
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

    def encode_with_sc(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        feats, mel_lens = self.frontend(wav, wav_lens, apply_specaug=apply_specaug, specaug_gen=specaug_gen)
        return self.encode_from_feats_with_sc(feats, mel_lens)

    def encode_from_feats(
        self, feats: torch.Tensor, mel_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc, enc_lens, valid_mask, _ = self.encode_from_feats_with_sc(feats, mel_lens)
        return enc, enc_lens, valid_mask
