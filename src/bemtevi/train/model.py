"""Phase 2 Custom PT-BR-Native ~81M Edge ASR: Hybrid FastConformer (C1 Bidir-STU) + RNN-T + CTC + W4A8 QAT.

Key architectural specs (verified in Phase 1.6A/1.6B):
- 8x FastConformer subsampling stem (80 ms frame rate, 256 stem channels -> d_model=512).
- 13 encoder blocks: SwiGLU macaron FFNs (ffn_hidden=1280) + Bidirectional RoPE QK-Norm MHSA (8 heads)
  + Bidirectional Padding-Masked Unit-Norm Hankel STU (K=16, float64 eigenvectors, k=3 local conv).
  All encoder & decoder Linear in_features are exact multiples of 128 (CQ4 / ORT MatMulNBits block_size=128).
- Offline algebraic folding (`fold_for_export`) converts every STU + k=3 local conv into a single standard
  `Conv1d(groups=512, k=63)` for 100% standard ONNX Runtime W4A8 / INT8 deployment (zero FFTs, no T<=384 cap).
- Hybrid RNN-T + CTC on shared encoder:
  * PredictionNet: Embedding(1024, 512) + 1-layer LSTM(512, 512) + RMSNorm(512)
  * JointNet: Linear(512->512) + Linear(512->512) -> SiLU -> Linear(512->1024)
  * Native CUDA `torchaudio.functional.rnnt_loss` + auxiliary CTC loss (`ctc_weight=0.3`).
- Optional W4A8 QAT (enabled in final 25-30% of training):
  * Symmetric INT4 group-128 weight STE fake-quant (aligned directly with ONNX Runtime MatMulNBits block_size=128!)
  * Per-row symmetric INT8 absmax activation STE fake-quant on Linear inputs.
  * Norms, STU filters, depthwise convs, stem convs, and embeddings kept unquantized (FP16/FP32, <1% bytes).
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bemtevi.train.blocks import (
    BidirectionalHankelSTUModule,
    ConformerConvModule,
    FastConformerSubsampling8x,
    LogMelFrontend,
    RMSNorm,
    RotaryEmbedding,
    _length_mask,
    compute_unit_norm_hankel_filters,
)


# ---------------------------------------------------------------------------
# W4A8 Fake-Quantization (Group-128 Symmetric INT4 Weights + Per-Row INT8 Activations)
# ---------------------------------------------------------------------------

def fake_quant_w4_g128_ste(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact ONNX Runtime MatMulNBits symmetric 4-bit block-128 weight fake quantization with STE.
    Matches ORT MatMulNBits(is_symmetric=True) bit-for-bit: scale = signed_absmax / -8.0, clamped [-8, 7].
    """
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        return w
    wg = w.view(out_f, in_f // group_size, group_size)
    idx = wg.detach().abs().argmax(dim=-1, keepdim=True)
    smax = torch.gather(wg.detach(), -1, idx)
    scale = smax / -8.0
    scale = torch.where(scale.abs() < 1e-8, torch.full_like(scale, 1e-8), scale)
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0) * scale
    q = q.view_as(w)
    return w + (q - w).detach()


def fake_quant_a8_block128_ste(x: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact ONNX Runtime MatMulNBits accuracy_level=4 per-128-block INT8 activation fake quant with STE."""
    K = x.size(-1)
    if K % group_size != 0:
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
        return x + (q - x).detach()
    xg = x.view(*x.shape[:-1], K // group_size, group_size)
    scale = xg.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(xg / scale), -127.0, 127.0) * scale
    q = q.view_as(x)
    return x + (q - x).detach()


class QATLinear(nn.Linear):
    """Drop-in nn.Linear that enables exact ORT-matched W4A8 STE fake-quant when `self.qat_active` is True."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, group_size: int = 128) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.group_size = group_size
        self.qat_active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            xq = fake_quant_a8_block128_ste(x, self.group_size)
            wq = fake_quant_w4_g128_ste(self.weight, self.group_size)
            return F.linear(xq, wq, self.bias)
        return F.linear(x, self.weight, self.bias)


# ---------------------------------------------------------------------------
# Phase 2 Encoder Blocks (QATLinear-enabled, C1 Bidir-STU -> Folded Conv1d k=63)
# ---------------------------------------------------------------------------

class SwiGLUFFNP2(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate = QATLinear(dim, hidden, bias=False)
        self.w_up = QATLinear(dim, hidden, bias=False)
        self.w_down = QATLinear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        h = self.w_down(self.dropout(h))
        return h * valid_mask.unsqueeze(-1).to(h.dtype)


class BidirectionalRoPEAttentionP2(nn.Module):
    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm = RMSNorm(dim)
        self.wq = QATLinear(dim, dim, bias=False)
        self.wk = QATLinear(dim, dim, bias=False)
        self.wv = QATLinear(dim, dim, bias=False)
        self.wo = QATLinear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
        self.attn_dropout = dropout
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))

        attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
        attn_bias.masked_fill_(~valid_mask.view(B, 1, 1, T), float("-inf"))

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=False
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.out_dropout(self.wo(y))
        return y * valid_mask.unsqueeze(-1).to(y.dtype)


class FastConformerBlockP2(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        n_heads: int,
        max_seq_len: int,
        stu_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.ffn1 = SwiGLUFFNP2(dim, ffn_hidden, dropout=dropout)
        self.attn = BidirectionalRoPEAttentionP2(dim, n_heads, max_seq_len=max_seq_len, dropout=dropout)
        phi_pos, phi_neg, sigma_scale = stu_buffers
        self.mixer = BidirectionalHankelSTUModule(dim, phi_pos, phi_neg, sigma_scale, local_kernel=3, dropout=dropout)
        # Swap mixer's pw_in and pw_out to QATLinear so W4A8 QAT covers every encoder 2D Linear uniformly!
        self.mixer.pw_in = QATLinear(dim, 2 * dim, bias=False)
        self.mixer.pw_out = QATLinear(dim, dim, bias=False)
        self.ffn2 = SwiGLUFFNP2(dim, ffn_hidden, dropout=dropout)
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + 0.5 * self.ffn1(x, valid_mask)
        x = x + self.attn(x, valid_mask)
        x = x + self.mixer(x, valid_mask)
        x = x + 0.5 * self.ffn2(x, valid_mask)
        return self.final_norm(x) * mask_f


# ---------------------------------------------------------------------------
# Hybrid RNN-T Prediction & Joint Networks
# ---------------------------------------------------------------------------

class RNNTPredictionNet(nn.Module):
    def __init__(self, vocab_size: int = 1024, pred_dim: int = 512, dropout: float = 0.05) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pred_dim = pred_dim
        self.embed = nn.Embedding(vocab_size, pred_dim)  # id 0 (<blk>) serves as SOS!
        self.lstm = nn.LSTM(pred_dim, pred_dim, num_layers=1, batch_first=True)
        self.norm = RMSNorm(pred_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = self.dropout(self.embed(tokens))
        out, new_state = self.lstm(x, state)
        return self.norm(out), new_state


class RNNTJointNet(nn.Module):
    def __init__(self, enc_dim: int = 512, pred_dim: int = 512, joint_dim: int = 512, vocab_size: int = 1024, dropout: float = 0.05) -> None:
        super().__init__()
        self.enc_proj = QATLinear(enc_dim, joint_dim, bias=True)
        self.pred_proj = QATLinear(pred_dim, joint_dim, bias=True)
        self.out_proj = QATLinear(joint_dim, vocab_size, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, enc_out: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        """Compute joint logits (B, T, U+1, V) from enc_out (B, T, De) and pred_out (B, U+1, Dp)."""
        e = self.enc_proj(enc_out).unsqueeze(2)    # (B, T, 1, J)
        p = self.pred_proj(pred_out).unsqueeze(1)  # (B, 1, U+1, J)
        h = self.dropout(F.silu(e + p))
        return self.out_proj(h)

    def step(self, enc_frame: torch.Tensor, pred_step: torch.Tensor) -> torch.Tensor:
        """Single-frame single-step joint projection for fast greedy/beam decoding: (B, De), (B, Dp) -> (B, V)."""
        h = F.silu(self.enc_proj(enc_frame) + self.pred_proj(pred_step))
        return self.out_proj(h)


# ---------------------------------------------------------------------------
# Full Phase 2 Hybrid FastConformer-RNNT-CTC Model (~81.1M)
# ---------------------------------------------------------------------------

@dataclass
class Phase2Config:
    vocab_size: int = 1024       # blank_id = 0
    n_mels: int = 80
    stem_channels: int = 256
    d_model: int = 512
    n_layers: int = 13
    n_heads: int = 8
    ffn_hidden: int = 1280
    max_seq_len: int = 384       # 384 * 80ms = 30.72s (removed once folded to Conv1d k=63!)
    stu_k: int = 16
    pred_dim: int = 512
    joint_dim: int = 512
    dropout: float = 0.05
    grad_checkpoint: bool = True
    init_seed: int = 42
    folded_k: int = 0            # 0 = train with Bidir Hankel STU; >0 (e.g. 63) = folded Conv1d(k=63) for Stage 2 QAT!
    freq_width: int = 27
    time_masks: int = 5


class FastConformerHybridASR(nn.Module):
    def __init__(self, cfg: Phase2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMelFrontend(n_mels=cfg.n_mels, freq_width=cfg.freq_width, time_masks=cfg.time_masks)
        self.stem = FastConformerSubsampling8x(cfg.n_mels, cfg.stem_channels, cfg.d_model)
        # Upgrade stem.out_proj to QATLinear (in_features = 2560 = 20 * 128!)
        self.stem.out_proj = QATLinear(cfg.stem_channels * 10, cfg.d_model, bias=True)

        stu_buffers = compute_unit_norm_hankel_filters(cfg.max_seq_len, cfg.stu_k)
        self.blocks = nn.ModuleList([
            FastConformerBlockP2(
                dim=cfg.d_model,
                ffn_hidden=cfg.ffn_hidden,
                n_heads=cfg.n_heads,
                max_seq_len=cfg.max_seq_len,
                stu_buffers=stu_buffers,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        if cfg.folded_k > 0:
            for blk in self.blocks:
                conv_mod = ConformerConvModule(cfg.d_model, kernel_size=cfg.folded_k, dropout=cfg.dropout)
                conv_mod.pw_in = QATLinear(cfg.d_model, 2 * cfg.d_model, bias=False)
                conv_mod.pw_out = QATLinear(cfg.d_model, cfg.d_model, bias=False)
                blk.mixer = conv_mod
        self.enc_norm = RMSNorm(cfg.d_model)
        self.ctc_head = QATLinear(cfg.d_model, cfg.vocab_size, bias=True)
        self.pred_net = RNNTPredictionNet(cfg.vocab_size, cfg.pred_dim, dropout=cfg.dropout)
        self.joint_net = RNNTJointNet(cfg.d_model, cfg.pred_dim, cfg.joint_dim, cfg.vocab_size, dropout=cfg.dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        def _gen(param_name: str) -> torch.Generator:
            h = int.from_bytes(hashlib.sha256(f"{self.cfg.init_seed}:{param_name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h & 0x7FFFFFFFFFFFFFFF)
            return g

        scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        scaled_suffixes = (".ffn1.w_down.weight", ".ffn2.w_down.weight", ".mixer.pw_out.weight", ".attn.wo.weight")

        with torch.no_grad():
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear):
                    wname = f"{name}.weight"
                    std = 0.02 * (scale if any(wname.endswith(s) for s in scaled_suffixes) else 1.0)
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(wname))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        if name == "stem.out_proj":
                            b = torch.empty(m.bias.shape, dtype=torch.float32).normal_(0.0, 0.05, generator=_gen(f"{name}.bias"))
                            m.bias.copy_(b.to(m.bias.dtype))
                        else:
                            m.bias.zero_()
                elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
                    fan_in = (m.in_channels // m.groups) * math.prod(m.kernel_size)
                    gain = 1.0 if name.endswith(".local_conv") else math.sqrt(2.0)
                    std = gain / math.sqrt(max(1, fan_in))
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, std, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, BidirectionalHankelSTUModule):
                    for pname in ("m_fwd_pos", "m_fwd_neg", "m_bwd_pos", "m_bwd_neg"):
                        p = getattr(m, pname)
                        z = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=_gen(f"{name}.{pname}"))
                        p.copy_((z * m.init_std.cpu()).to(p.dtype))
                elif isinstance(m, nn.Embedding):
                    w = torch.empty(m.weight.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=_gen(f"{name}.weight"))
                    m.weight.copy_(w.to(m.weight.dtype))
                elif isinstance(m, nn.LSTM):
                    for pname, p in m.named_parameters():
                        if "bias" in pname:
                            p.zero_()
                            # Forget-gate bias = +1.0 for stable LSTM memory
                            n_h = p.numel() // 4
                            p[n_h : 2 * n_h].fill_(1.0)
                        else:
                            std = 1.0 / math.sqrt(m.hidden_size)
                            w = torch.empty(p.shape, dtype=torch.float32).uniform_(-std, std, generator=_gen(f"{name}.{pname}"))
                            p.copy_(w.to(p.dtype))

    def set_qat(self, active: bool) -> None:
        for m in self.modules():
            if isinstance(m, QATLinear):
                m.qat_active = bool(active)

    def encode(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, mel_lens = self.frontend(wav, wav_lens, apply_specaug=apply_specaug, specaug_gen=specaug_gen)
        x, enc_lens = self.stem(feats, mel_lens)
        valid_mask = _length_mask(enc_lens, x.size(1))

        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, valid_mask, use_reentrant=False)
            else:
                x = blk(x, valid_mask)

        x = self.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
        return x, enc_lens, valid_mask

    def forward_hybrid(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        rnnt_targets: torch.Tensor,
        apply_specaug: bool = False,
        specaug_gen: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning encoder outputs, CTC logits (B, T, V), and RNN-T joint logits (B, T, U+1, V).

        Args:
            rnnt_targets: (B, U) int64 padded target token IDs (blank=0 used as SOS prepended automatically).
        """
        enc, enc_lens, valid_mask = self.encode(wav, wav_lens, apply_specaug=apply_specaug, specaug_gen=specaug_gen)
        ctc_logits = self.ctc_head(enc)  # (B, T, V)

        # Prepend blank (0) as SOS to rnnt_targets -> (B, U + 1)
        B = rnnt_targets.size(0)
        sos = torch.zeros((B, 1), dtype=torch.long, device=rnnt_targets.device)
        pred_in = torch.cat([sos, rnnt_targets.long()], dim=1)
        pred_out, _ = self.pred_net(pred_in)  # (B, U + 1, Dp)

        joint_logits = self.joint_net(enc, pred_out)  # (B, T, U + 1, V)
        return {
            "enc": enc,
            "enc_lens": enc_lens,
            "valid_mask": valid_mask,
            "ctc_logits": ctc_logits,
            "joint_logits": joint_logits,
        }

    @torch.no_grad()
    def decode_rnnt_greedy(
        self,
        enc: torch.Tensor,
        enc_lens: torch.Tensor,
        sp: spm.SentencePieceProcessor,
        max_sym_per_frame: int = 5,
    ) -> list[str]:
        """Exact frame-synchronous RNN-T greedy decoding (fast batched/per-utt over 80 ms frames)."""
        B, T_max, _ = enc.shape
        device = enc.device
        # Pre-project encoder frames once for the whole utterance!
        enc_proj = self.joint_net.enc_proj(enc)  # (B, T, J)

        texts: list[str] = []
        for b in range(B):
            T_b = int(enc_lens[b].item())
            hyps: list[int] = []
            # Initial prediction net step on SOS (blank = 0)
            tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            pred_h, state = self.pred_net(tok, None)
            pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])  # (1, J)

            for t in range(T_b):
                e_t = enc_proj[b : b + 1, t, :]  # (1, J)
                emitted = 0
                while emitted < max_sym_per_frame:
                    logits = self.joint_net.out_proj(F.silu(e_t + pred_p))  # (1, V)
                    k = int(logits.argmax(dim=-1).item())
                    if k == 0:  # blank -> advance to next audio frame
                        break
                    hyps.append(k)
                    emitted += 1
                    tok.fill_(k)
                    pred_h, state = self.pred_net(tok, state)
                    pred_p = self.joint_net.pred_proj(pred_h[:, 0, :])
            texts.append(sp.decode(hyps).strip())
        return texts

    def fold_for_export(self, half_width: int = 31, keep_qat_linear: bool = False, export_max_seq_len: int = 1024) -> "FastConformerHybridASR":
        """Return a deployment/QAT copy with every BidirectionalHankelSTU folded algebraically into
        a standard depthwise Conv1d(groups=d_model, k=2*half_width+1) and RoPE extended to export_max_seq_len.
        """
        m = copy.deepcopy(self).eval()
        m.set_qat(False)
        for blk in m.blocks:
            if isinstance(blk.mixer, BidirectionalHankelSTUModule):
                conv_mod = blk.mixer.fold_to_conformer_conv(half_width=half_width)
                if keep_qat_linear:
                    pw_in = QATLinear(self.cfg.d_model, 2 * self.cfg.d_model, bias=False)
                    pw_out = QATLinear(self.cfg.d_model, self.cfg.d_model, bias=False)
                    pw_in.weight.data.copy_(conv_mod.pw_in.weight.data)
                    pw_out.weight.data.copy_(conv_mod.pw_out.weight.data)
                    conv_mod.pw_in = pw_in
                    conv_mod.pw_out = pw_out
                blk.mixer = conv_mod
            if export_max_seq_len > self.cfg.max_seq_len:
                blk.attn.rope = RotaryEmbedding(blk.attn.head_dim, max_seq_len=export_max_seq_len).to(blk.attn.wq.weight.device)
        m.cfg = copy.deepcopy(self.cfg)
        m.cfg.folded_k = 2 * half_width + 1
        return m

    def split_muon_adamw_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Muon on 2D hidden encoder linear matrices; AdamW on stem, STU m_Â±, convs, norms,
        biases, CTC head, and RNN-T prediction/joint networks.
        """
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_block_linear = (
                name.startswith("blocks.")
                and name.endswith(".weight")
                and p.ndim == 2
                and ".norm" not in name
                and "m_fwd" not in name
                and "m_bwd" not in name
            )
            if is_hidden_block_linear:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params

    def count_params(self) -> dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        muon_p, adamw_p = self.split_muon_adamw_params()
        enc_p = sum(p.numel() for n, p in self.named_parameters() if not (n.startswith("pred_net.") or n.startswith("joint_net.")))
        dec_p = tot - enc_p
        return {
            "total": tot,
            "encoder_ctc": enc_p,
            "rnnt_decoder": dec_p,
            "muon": sum(p.numel() for p in muon_p),
            "adamw": sum(p.numel() for p in adamw_p),
        }

