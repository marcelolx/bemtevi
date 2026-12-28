"""Phase 5 — Gate 5C.1: Unlabeled PT-BR Speech-JEPA Pretraining Bake-Off + 2612.26987 Probe + 40h Fine-Tune.

4 Controlled Arms x 2 Seeds (42, 43) strictly local on GTX 1650 FP32 ($0.00 cloud, mem_frac=0.78):
  1. `5c_scratch`       : 40h supervised from scratch (exact Gate 4.1A `41a_g6` anchor)
  2. `5c_levjepa`       : LeVJEPA (arXiv:2608.27395) — single encoder + MLP projector + SIGReg + SADL + 75% frame drop
  3. `5c_levjepa_e2ewam`: LeVJEPA + E2EWAM (arXiv:2611.41351) — adds 5-line rFFT temporal frequency domain loss +
                          modulation guard + silence energy mask
  4. `5c_spidr2_logcosh`: Clean-room SpidR 2.0 (arXiv:2611.01143) + ReJEPA overflow-safe log-cosh (arXiv:2611.31910) —
                          online EMA teacher multi-layer [2, 5, 7] targets + span-masked student

Guardrails:
  - Verifies SHA-256 of `phase5/gate5c_prereg.json` strictly before any GPU run.
  - Pretraining uses waveforms ONLY from `data/train_v5_clean.jsonl` (never reads transcripts) and
    explicitly excludes 100% of audio paths in `val`, `fleurs_test`, `cv_test`, and `dev_multidomain`.
  - 100% clean-room PyTorch (ZERO Meta SpidR 2.0 CC-BY-NC-4.0 weights).
  - Enforces 2612.26987 guardrail: measures BOTH pre-FT effective rank (`erank`), temporal modulation ratio,
    and 300-step frozen-encoder linear CTC probe WER BEFORE 40h fine-tuning, AND full 40h fine-tuned
    FP32 + Folded-k63 W4A8 WER/CER/tcWER/Punct F1 with 10,000-resample paired cluster bootstraps!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

from bemtevi.train.blocks import _length_mask
from bemtevi.train.muon import HybridMuon
from bemtevi.v2.augment_v2 import make_disjoint_noisy_view
from bemtevi.v2.metrics_v2 import (
    compute_v2_utterance_stats,
    ctc_greedy_decode,
    paired_cluster_bootstrap_v2,
)
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.run_gate41a import (
    CPUEma,
    DurationBucketBatchSampler,
    Gate41ADataset,
    collate_hybrid,
    cosine_lr_mult,
    evaluate_v2,
    read_wav_fast,
    seed_everything,
)
from bemtevi.v2.tokenizer import SAMPLE_RATE, repo_root, wav_nframes


def verify_prereg_sha256(prereg_path: Path, sha_path: Path) -> tuple[dict, str]:
    assert prereg_path.exists(), f"Missing prereg: {prereg_path}"
    assert sha_path.exists(), f"Missing sha lock: {sha_path}"
    raw = prereg_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual == expected, f"Prereg SHA-256 mismatch: actual={actual} expected={expected}"
    return json.loads(raw.decode("utf-8")), actual


def log_cosh_safe(x: torch.Tensor) -> torch.Tensor:
    """ReJEPA overflow-safe log-cosh: |x| + softplus(-2|x|) - log(2)."""
    ax = x.abs()
    return ax + F.softplus(-2.0 * ax) - math.log(2.0)


def sigreg_epps_pulley_loss(z: torch.Tensor, num_slices: int = 128) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (SIGReg) via Epps-Pulley characteristic-function test.

    Args:
        z: (N, D) float32 valid projected embeddings.
    """
    if z.size(0) < 8:
        return torch.zeros((), device=z.device, dtype=torch.float32)
    z_f = z.float()
    D = z_f.size(-1)
    # Random unit projection slices
    A = F.normalize(torch.randn((D, num_slices), device=z.device, dtype=torch.float32), dim=0)
    proj = z_f @ A  # (N, M)

    # Quadrature grid on [0.2, 3.0] with standard normal weight exp(-t^2 / 2)
    t_grid = torch.linspace(0.2, 3.0, 17, device=z.device, dtype=torch.float32)  # (K,)
    phi0 = torch.exp(-0.5 * t_grid.square())  # (K,)
    dt = float(t_grid[1].item() - t_grid[0].item())

    xt = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (N, M, K)
    cos_m = xt.cos().mean(dim=0)  # (M, K)
    sin_m = xt.sin().mean(dim=0)  # (M, K)
    diff2 = (cos_m - phi0.view(1, -1)).square() + sin_m.square()
    # Integrate weighted squared CF error (scale *2 for symmetric negative half-axis)
    stat = (diff2 * phi0.view(1, -1)).sum(dim=-1) * (2.0 * dt)
    return stat.mean()


def encode_blocks_custom(
    model: FastConformerV2ASR,
    x_stem: torch.Tensor,
    enc_lens: torch.Tensor,
    return_layers: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    """Run FastConformerV2 blocks + enc_norm starting from stem output, optionally collecting intermediate layers."""
    valid_mask = _length_mask(enc_lens, x_stem.size(1))
    x = x_stem * valid_mask.unsqueeze(-1).to(x_stem.dtype)
    layer_outs: dict[int, torch.Tensor] = {}
    want = set(return_layers) if return_layers is not None else set()
    for i, blk in enumerate(model.blocks):
        x = blk(x, valid_mask)
        if i in want:
            layer_outs[i] = x
    x = model.enc_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
    if return_layers is not None and (len(model.blocks) - 1) in want:
        # Use final post-enc_norm representation for top layer
        layer_outs[len(model.blocks) - 1] = x
    return x, valid_mask, layer_outs


# ---------------------------------------------------------------------------
# 1. Unlabeled 600h PT-BR Waveform-Only Dataset & Deterministic Streamer
# ---------------------------------------------------------------------------

def build_unlabeled_index(
    pretrain_jsonl: Path,
    excluded_manifests: list[Path],
    data_root: Path,
    min_sec: float,
    max_sec: float,
) -> tuple[list[tuple[str, int]], dict]:
    """Load unique waveform paths & lengths ONLY (strictly ignores transcripts) with zero eval overlap."""
    excluded_audios: set[str] = set()
    excl_counts: dict[str, int] = {}
    for mp in excluded_manifests:
        c = 0
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    excluded_audios.add(json.loads(line)["audio"])
                    c += 1
        excl_counts[mp.name] = c

    min_nf = int(min_sec * SAMPLE_RATE)
    max_nf = int(max_sec * SAMPLE_RATE)
    seen: set[str] = set()
    items: list[tuple[str, int]] = []
    n_excluded_hit = 0
    n_total_rows = 0

    with pretrain_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_total_rows += 1
            r = json.loads(line)
            aud = r["audio"]
            if aud in excluded_audios:
                n_excluded_hit += 1
                continue
            if aud in seen:
                continue
            seen.add(aud)
            wav_p = str(data_root / aud)
            nf = int(r["nframes"]) if "nframes" in r else wav_nframes(Path(wav_p))
            if min_nf <= nf <= max_nf:
                items.append((wav_p, nf))

    # Verify zero overlap explicitly
    final_rel = {Path(p).relative_to(data_root).as_posix() for p, _ in items}
    overlap_after = len(final_rel & excluded_audios)
    assert overlap_after == 0, f"FATAL LEAKAGE: {overlap_after} overlapping unlabeled clips!"

    audit = {
        "source_manifest": pretrain_jsonl.name,
        "total_source_rows": n_total_rows,
        "excluded_manifests_rows": excl_counts,
        "excluded_hits_removed": n_excluded_hit,
        "unique_valid_unlabeled_clips": len(items),
        "total_unlabeled_hours": round(sum(nf for _, nf in items) / (SAMPLE_RATE * 3600.0), 2),
        "verified_zero_overlap_with_all_eval_and_test": overlap_after == 0,
        "transcripts_read": False,
    }
    return items, audit


class UnlabeledPairDataset(Dataset):
    """Returns deterministic (clean_gain_wav, disjoint_noisy_wav) pairs with ZERO transcript access."""

    def __init__(self, items: list[tuple[str, int]], seed: int, noisy_prob: float = 0.85) -> None:
        self.items = items
        self.seed = int(seed)
        self.noisy_prob = float(noisy_prob)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, pair_idx: tuple[int, int]):
        # pair_idx = (item_idx, stream_nonce) for deterministic step-indexed noise across arms
        idx, nonce = pair_idx
        wav_p, _ = self.items[idx]
        wav = read_wav_fast(wav_p)
        rng = np.random.default_rng(self.seed * 1_000_003 + nonce * 997 + idx)
        gain_c = float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
        wav_c = np.clip(wav * gain_c, -1.0, 1.0).astype(np.float32)
        if rng.random() < self.noisy_prob:
            wav_n = make_disjoint_noisy_view(wav, sr=SAMPLE_RATE, rng=rng)
        else:
            gain_n = float(10.0 ** (rng.uniform(-6.0, 4.0) / 20.0))
            wav_n = np.clip(wav * gain_n, -1.0, 1.0).astype(np.float32)
        return wav_c, wav_n


def build_pretrain_batches(
    items: list[tuple[str, int]],
    n_steps: int,
    max_batch_sec: float,
    max_batch_size: int,
    seed: int,
) -> list[list[tuple[int, int]]]:
    """Build exact deterministic stream of `n_steps` duration-bucketed unlabeled batches."""
    rng = random.Random(seed * 7919 + 501)
    max_samples = int(max_batch_sec * SAMPLE_RATE)
    n_items = len(items)
    batches: list[list[tuple[int, int]]] = []
    nonce = 0

    while len(batches) < n_steps:
        # Sample a chunk of 4096 random indices, sort with jitter for tight duration bucketing
        pool = [rng.randrange(n_items) for _ in range(4096)]
        pool.sort(key=lambda i: items[i][1] * rng.uniform(0.95, 1.05))
        cur: list[tuple[int, int]] = []
        cur_max = 0
        local_batches: list[list[tuple[int, int]]] = []
        for idx in pool:
            L = items[idx][1]
            new_max = max(cur_max, L)
            if cur and (len(cur) >= max_batch_size or new_max * (len(cur) + 1) > max_samples):
                local_batches.append(cur)
                cur = [(idx, nonce)]
                cur_max = L
            else:
                cur.append((idx, nonce))
                cur_max = new_max
            nonce += 1
        if cur:
            local_batches.append(cur)
        rng.shuffle(local_batches)
        batches.extend(local_batches)
    return batches[:n_steps]


def collate_unlabeled(batch: list[tuple[np.ndarray, np.ndarray]]):
    B = len(batch)
    lens = [len(w1) for w1, _ in batch]
    max_w = max(lens)
    w1_t = torch.zeros((B, max_w), dtype=torch.float32)
    w2_t = torch.zeros((B, max_w), dtype=torch.float32)
    len_t = torch.tensor(lens, dtype=torch.long)
    for i, (w1, w2) in enumerate(batch):
        w1_t[i, : len(w1)] = torch.from_numpy(w1)
        w2_t[i, : len(w2)] = torch.from_numpy(w2)
    return w1_t, w2_t, len_t


# ---------------------------------------------------------------------------
# 2. Pretraining Loops (LeVJEPA, LeVJEPA+E2EWAM, Clean-Room SpidR 2.0 + LogCosh)
# ---------------------------------------------------------------------------

def sample_stratified_keep_indices(
    enc_lens: torch.Tensor,
    keep_ratio: float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample sorted kept frame indices (75% frame drop -> 25% kept) stratified across utterance duration.

    Returns:
        idx_pad: (B, T_keep_max) long indices clamped to [0, T-1]
        keep_lens: (B,) long valid kept lengths
        keep_mask: (B, T_keep_max) bool mask
    """
    B = enc_lens.size(0)
    lens_cpu = enc_lens.cpu().tolist()
    idx_lists: list[list[int]] = []
    keep_lens_list: list[int] = []
    for L in lens_cpu:
        K = max(4, int(round(keep_ratio * L)))
        K = min(K, L)
        # Stratified bin selection ensures uniform temporal coverage while keeping randomness
        edges = np.linspace(0, L, K + 1, dtype=np.int64)
        chosen: list[int] = []
        for bi in range(K):
            lo = int(edges[bi])
            hi = max(lo + 1, int(edges[bi + 1]))
            hi = min(hi, L)
            if hi <= lo:
                chosen.append(min(lo, L - 1))
            else:
                r = int(torch.randint(lo, hi, (1,), generator=gen, device="cpu").item())
                chosen.append(r)
        idx_lists.append(chosen)
        keep_lens_list.append(K)

    max_k = max(keep_lens_list)
    idx_pad = torch.zeros((B, max_k), dtype=torch.long)
    keep_mask = torch.zeros((B, max_k), dtype=torch.bool)
    for b, lst in enumerate(idx_lists):
        K = len(lst)
        idx_pad[b, :K] = torch.tensor(lst, dtype=torch.long)
        keep_mask[b, :K] = True
    return idx_pad, torch.tensor(keep_lens_list, dtype=torch.long), keep_mask


def compute_levjepa_segment_invariance(
    z1: torch.Tensor,
    idx1: torch.Tensor,
    klen1: torch.Tensor,
    z2: torch.Tensor,
    idx2: torch.Tensor,
    klen2: torch.Tensor,
    enc_lens: torch.Tensor,
    segment_frames: int = 6,
) -> torch.Tensor:
    """Align View 1 & View 2 projected representations per ~480ms temporal segment + global utterance mean."""
    B, _, D = z1.shape
    seg_losses: list[torch.Tensor] = []
    glob_losses: list[torch.Tensor] = []

    for b in range(B):
        k1 = int(klen1[b].item())
        k2 = int(klen2[b].item())
        L = int(enc_lens[b].item())
        v1 = z1[b, :k1]
        v2 = z2[b, :k2]
        glob_losses.append(F.mse_loss(v1.mean(dim=0), v2.mean(dim=0)))

        n_seg = max(1, (L + segment_frames - 1) // segment_frames)
        s1 = idx1[b, :k1] // segment_frames
        s2 = idx2[b, :k2] // segment_frames
        for seg_id in range(n_seg):
            m1 = s1 == seg_id
            m2 = s2 == seg_id
            if m1.any() and m2.any():
                seg_losses.append(F.mse_loss(v1[m1].mean(dim=0), v2[m2].mean(dim=0)))

    l_glob = torch.stack(glob_losses).mean()
    l_seg = torch.stack(seg_losses).mean() if seg_losses else l_glob
    return 0.7 * l_seg + 0.3 * l_glob


def _pool_mel_energy_8x(
    feats_clean: torch.Tensor,
    enc_lens: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 8x average pooling of log-Mel frame energy aligned to encoder length T_enc."""
    B, T_mel, _ = feats_clean.shape
    T_enc = int(enc_lens.max().item())
    e_mel = feats_clean.mean(dim=-1).unsqueeze(1)  # (B, 1, T_mel)
    pad_needed = max(0, T_enc * 8 - T_mel)
    if pad_needed > 0:
        e_mel = F.pad(e_mel, (0, pad_needed), mode="replicate")
    e_8x = F.avg_pool1d(e_mel, kernel_size=8, stride=8).squeeze(1)[:, :T_enc]  # (B, T_enc)
    return e_8x


def compute_active_energy_mask(
    feats_clean: torch.Tensor,
    mel_lens: torch.Tensor,
    enc_lens: torch.Tensor,
    quantile: float = 0.20,
) -> torch.Tensor:
    """Compute 8x-aligned boolean active-speech mask (1 = speech, 0 = silence) from clean log-Mel energy."""
    B = feats_clean.size(0)
    T_enc = int(enc_lens.max().item())
    e_8x = _pool_mel_energy_8x(feats_clean, enc_lens)
    act = torch.zeros((B, T_enc), dtype=torch.bool, device=feats_clean.device)
    for b in range(B):
        L_e = int(enc_lens[b].item())
        ev = e_8x[b, :L_e].float()
        thresh = torch.quantile(ev, quantile)
        m = ev >= thresh
        if int(m.sum().item()) < max(4, L_e // 2):
            m = torch.ones_like(m, dtype=torch.bool)
        act[b, :L_e] = m
    return act


def compute_e2ewam_temporal_freq_loss(
    model: FastConformerV2ASR,
    projector: nn.Module,
    x1_stem: torch.Tensor,
    x2_stem: torch.Tensor,
    feats_clean: torch.Tensor,
    mel_lens: torch.Tensor,
    enc_lens: torch.Tensor,
    act_mask: torch.Tensor,
    crop_ratio: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """E2EWAM 5-line Temporal Frequency Domain Loss + anti-slow-feature modulation preservation on active speech crop."""
    B, T_enc, D = x1_stem.shape
    device = x1_stem.device
    crop_lens: list[int] = []
    c1_list: list[torch.Tensor] = []
    c2_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    mel_e_list: list[torch.Tensor] = []

    e_8x = _pool_mel_energy_8x(feats_clean, enc_lens)
    for b in range(B):
        L_e = int(enc_lens[b].item())
        W = min(L_e, max(16, int(round(crop_ratio * L_e))))
        act_f = act_mask[b, :L_e].float()
        if L_e > W:
            csum = F.pad(act_f.cumsum(0), (1, 0))
            win_sums = csum[W:] - csum[:-W]
            t0 = int(win_sums.argmax().item())
        else:
            t0 = 0
        c1_list.append(x1_stem[b, t0 : t0 + W])
        c2_list.append(x2_stem[b, t0 : t0 + W])
        act_list.append(act_mask[b, t0 : t0 + W])
        mel_e_list.append(e_8x[b, t0 : t0 + W].float())
        crop_lens.append(W)

    max_w = max(crop_lens)
    c1_pad = torch.zeros((B, max_w, D), device=device, dtype=x1_stem.dtype)
    c2_pad = torch.zeros((B, max_w, D), device=device, dtype=x2_stem.dtype)
    act_pad = torch.zeros((B, max_w), device=device, dtype=torch.bool)
    mel_pad = torch.zeros((B, max_w), device=device, dtype=torch.float32)
    for b, W in enumerate(crop_lens):
        c1_pad[b, :W] = c1_list[b]
        c2_pad[b, :W] = c2_list[b]
        act_pad[b, :W] = act_list[b]
        mel_pad[b, :W] = mel_e_list[b]

    cl_t = torch.tensor(crop_lens, dtype=torch.long, device=device)
    enc_2b, _, _ = encode_blocks_custom(model, torch.cat([c1_pad, c2_pad], dim=0), torch.cat([cl_t, cl_t], dim=0))
    z_2b = projector(enc_2b)
    zc1, zc2 = z_2b[:B], z_2b[B:]

    # 5-line Temporal Frequency Domain Loss (mean-centered active speech frames, drop DC k=0!)
    act_f = act_pad.unsqueeze(-1).float()
    denom = act_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    z1_c = (zc1.float() - (zc1.float() * act_f).sum(dim=1, keepdim=True) / denom) * act_f
    z2_c = (zc2.float() - (zc2.float() * act_f).sum(dim=1, keepdim=True) / denom) * act_f
    mag1 = torch.fft.rfft(z1_c, dim=1)[:, 1:, :].abs()
    mag2 = torch.fft.rfft(z2_c, dim=1)[:, 1:, :].abs()
    l_freq_consist = F.smooth_l1_loss(torch.log1p(mag1), torch.log1p(mag2))

    # Anti-slow-feature modulation preservation: align non-DC temporal power spectrum to clean Mel envelope
    p_lat = mag1.pow(2).mean(dim=-1)  # (B, F_bins-1)
    p_lat = p_lat / p_lat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    mel_c = (mel_pad - (mel_pad * act_pad.float()).sum(dim=1, keepdim=True) / act_pad.float().sum(dim=1, keepdim=True).clamp_min(1.0)) * act_pad.float()
    p_mel = torch.fft.rfft(mel_c, dim=1)[:, 1:].abs().pow(2)
    p_mel = p_mel / p_mel.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    l_mod = F.l1_loss(p_lat, p_mel.detach())
    return l_freq_consist, l_mod


def build_span_mask(
    enc_lens: torch.Tensor,
    mask_ratio: float,
    span_len: int,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    B = enc_lens.size(0)
    T_max = int(enc_lens.max().item())
    mask = torch.zeros((B, T_max), dtype=torch.bool)
    for b in range(B):
        L = int(enc_lens[b].item())
        if L <= 2:
            continue
        n_target = max(1, int(round(L * mask_ratio)))
        n_spans = max(1, int(math.ceil(n_target / float(span_len))))
        for _ in range(n_spans):
            w = min(span_len, max(1, L - 1))
            t0 = int(torch.randint(0, max(1, L - w + 1), (1,), generator=gen, device="cpu").item())
            mask[b, t0 : t0 + w] = True
        # Ensure at least 2 unmasked context frames remain
        if int((~mask[b, :L]).sum().item()) < 2:
            mask[b, 0] = False
            mask[b, L - 1] = False
    return mask.to(device)


def pretrain_encoder_arm(
    arm: dict,
    seed: int,
    prereg_5c1: dict,
    unlabeled_items: list[tuple[str, int]],
    run_dir: Path,
    device: torch.device,
) -> tuple[Path, dict]:
    """Run unlabeled Speech-JEPA pretraining for a single (arm, seed) and save encoder checkpoint."""
    arm_name = arm["name"]
    method = arm["pretrain_method"]
    pt_ckpt = run_dir / "pretrained_encoder.pt"
    pt_meta = run_dir / "pretrain_summary.json"
    if pt_ckpt.exists() and pt_meta.exists():
        print(f"[SKIP PRETRAIN] {arm_name}_s{seed} already exists -> {pt_ckpt}", flush=True)
        return pt_ckpt, json.loads(pt_meta.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    m_cfg = prereg_5c1["model_config"]
    pt_cfg = prereg_5c1["pretraining"]

    cfg = V2Config(
        vocab_size=int(m_cfg["vocab_size"]),
        n_mels=int(m_cfg["n_mels"]),
        stem_channels=int(m_cfg["stem_channels"]),
        d_model=int(m_cfg["d_model"]),
        n_layers=int(m_cfg["n_layers"]),
        n_heads=int(m_cfg["n_heads"]),
        ffn_hidden=int(m_cfg["ffn_hidden"]),
        max_seq_len=int(m_cfg["max_seq_len"]),
        stu_k=int(m_cfg["stu_k"]),
        pred_dim=int(m_cfg["pred_dim"]),
        joint_dim=int(m_cfg["joint_dim"]),
        dropout=float(pt_cfg["dropout"]),
        grad_checkpoint=False,
        init_seed=seed,
        use_g6_attn_gate=bool(m_cfg["use_g6_attn_gate"]),
        g6_init_bias=float(m_cfg["g6_init_bias"]),
        use_direct_ag=bool(m_cfg["use_direct_ag"]),
        freq_width=15,
        time_masks=2,
    )

    seed_everything(seed)
    model = FastConformerV2ASR(cfg).to(device)
    seed_everything(seed)

    # Freeze unused ASR heads during pretraining
    for mod in (model.ctc_head, model.pred_net, model.joint_net):
        for p in mod.parameters():
            p.requires_grad_(False)

    if method == "none":
        enc_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(("stem.", "blocks.", "enc_norm."))}
        torch.save({"encoder_state_dict": enc_sd, "arm": arm_name, "seed": seed, "steps": 0}, pt_ckpt)
        meta = {"arm": arm_name, "seed": seed, "pretrain_method": "none", "steps": 0, "elapsed_sec": 0.0, "peak_vram_mib": 0.0}
        pt_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        del model
        return pt_ckpt, meta

    D = cfg.d_model
    extra_adamw_params: list[nn.Parameter] = []
    projector: nn.Module | None = None
    teacher: FastConformerV2ASR | None = None
    predictors: nn.ModuleDict | None = None
    mask_token: nn.Parameter | None = None

    if method in ("levjepa", "levjepa_e2ewam"):
        sub_cfg = pt_cfg[method]
        proj_dim = int(sub_cfg["proj_dim"])
        projector = nn.Sequential(
            nn.Linear(D, proj_dim, bias=False),
            nn.LayerNorm(proj_dim, elementwise_affine=False),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim, bias=False),
        ).to(device)
        extra_adamw_params.extend(list(projector.parameters()))
        noisy_prob = float(sub_cfg["noisy_view_prob"])
    elif method == "spidr2_logcosh":
        sub_cfg = pt_cfg["spidr2_logcosh"]
        teacher = copy.deepcopy(model).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        target_layers = tuple(int(i) for i in sub_cfg["target_layers_0idx"])
        predictors = nn.ModuleDict({
            str(lidx): nn.Sequential(
                nn.Linear(D, D, bias=True),
                nn.SiLU(),
                nn.Linear(D, D, bias=True),
            )
            for lidx in target_layers
        }).to(device)
        mask_token = nn.Parameter(torch.zeros((1, 1, D), device=device, dtype=torch.float32))
        nn.init.normal_(mask_token, mean=0.0, std=0.02)
        extra_adamw_params.extend(list(predictors.parameters()))
        extra_adamw_params.append(mask_token)
        noisy_prob = float(sub_cfg["noisy_student_prob"])
    else:
        raise ValueError(f"Unknown pretrain_method: {method}")

    muon_params, adamw_params = model.split_muon_adamw_params()
    adamw_params = adamw_params + extra_adamw_params
    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=float(pt_cfg["lr_muon"]),
        lr_adamw=float(pt_cfg["lr_adamw"]),
        weight_decay=float(pt_cfg["wd"]),
    )

    total_steps = int(pt_cfg["steps"])
    warmup_steps = max(1, int(total_steps * float(pt_cfg["warmup_frac"])))
    batches = build_pretrain_batches(
        unlabeled_items,
        n_steps=total_steps,
        max_batch_sec=float(pt_cfg["max_batch_sec"]),
        max_batch_size=int(pt_cfg["max_batch_size"]),
        seed=seed,
    )
    ds = UnlabeledPairDataset(unlabeled_items, seed=seed, noisy_prob=noisy_prob)
    loader = DataLoader(
        ds,
        batch_sampler=batches,
        collate_fn=collate_unlabeled,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n=== 5C.1 PRETRAIN: {arm_name}_s{seed} ({method}) | {total_steps} steps | "
        f"unlabeled_pool={len(unlabeled_items):,} clips ===",
        flush=True,
    )
    t0 = time.perf_counter()
    t_win = t0
    loss_hist: list[dict] = []
    win_loss = 0.0
    win_aux1 = 0.0
    win_aux2 = 0.0
    win_cnt = 0
    total_audio_sec = 0.0

    model.train()
    if projector is not None:
        projector.train()
    if predictors is not None:
        predictors.train()

    for step_idx, (w1, w2, wlens) in enumerate(loader, start=1):
        total_audio_sec += float(wlens.sum().item()) / float(SAMPLE_RATE)
        w1 = w1.to(device, non_blocking=True)
        w2 = w2.to(device, non_blocking=True)
        wlens_d = wlens.to(device, non_blocking=True)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed * 1_000_003 + step_idx * 131)

        opt.zero_grad(set_to_none=True)

        if method in ("levjepa", "levjepa_e2ewam"):
            assert projector is not None
            feats1, ml1 = model.frontend(w1, wlens_d, apply_specaug=False)
            feats2, ml2 = model.frontend(w2, wlens_d, apply_specaug=True, specaug_gen=gen)
            x1_stem, enc_lens = model.stem(feats1, ml1)
            x2_stem, _ = model.stem(feats2, ml2)

            keep_ratio = 1.0 - float(sub_cfg["frame_drop_ratio"])
            idx1, klen1, kmask1 = sample_stratified_keep_indices(enc_lens, keep_ratio=keep_ratio, gen=gen)
            idx2, klen2, kmask2 = sample_stratified_keep_indices(enc_lens, keep_ratio=keep_ratio, gen=gen)
            idx1_d, klen1_d, kmask1_d = idx1.to(device), klen1.to(device), kmask1.to(device)
            idx2_d, klen2_d, kmask2_d = idx2.to(device), klen2.to(device), kmask2.to(device)

            B = w1.size(0)
            b_idx = torch.arange(B, device=device).unsqueeze(1)
            x1_sub = x1_stem[b_idx, idx1_d] * kmask1_d.unsqueeze(-1).to(x1_stem.dtype)
            x2_sub = x2_stem[b_idx, idx2_d] * kmask2_d.unsqueeze(-1).to(x2_stem.dtype)

            # Single shared encoder forward on 75%-dropped compacted sequences!
            enc_2b, _, _ = encode_blocks_custom(model, torch.cat([x1_sub, x2_sub], dim=0), torch.cat([klen1_d, klen2_d], dim=0))
            z_2b = projector(enc_2b)
            z1, z2 = z_2b[:B], z_2b[B:]

            l_inv = compute_levjepa_segment_invariance(
                z1, idx1_d, klen1_d, z2, idx2_d, klen2_d, enc_lens, segment_frames=int(sub_cfg["segment_frames"])
            )

            if method == "levjepa_e2ewam":
                act_mask = compute_active_energy_mask(
                    feats1, ml1, enc_lens, quantile=float(sub_cfg["silence_energy_quantile"])
                )
                act_k1 = act_mask[b_idx, idx1_d] & kmask1_d
                act_k2 = act_mask[b_idx, idx2_d] & kmask2_d
                z_valid = torch.cat([z1[act_k1], z2[act_k2]], dim=0)
            else:
                z_valid = torch.cat([z1[kmask1_d], z2[kmask2_d]], dim=0)

            l_sig = sigreg_epps_pulley_loss(z_valid, num_slices=int(sub_cfg["sigreg_num_slices"]))
            loss = l_inv + float(sub_cfg["sigreg_weight"]) * l_sig
            aux1_val = float(l_inv.detach().item())
            aux2_val = float(l_sig.detach().item())

            if method == "levjepa_e2ewam":
                l_freq, l_mod = compute_e2ewam_temporal_freq_loss(
                    model,
                    projector,
                    x1_stem,
                    x2_stem,
                    feats1,
                    ml1,
                    enc_lens,
                    act_mask,
                    crop_ratio=float(sub_cfg["e2ewam_crop_ratio"]),
                )
                loss = loss + float(sub_cfg["e2ewam_weight"]) * l_freq + float(sub_cfg["e2ewam_mod_weight"]) * l_mod
                aux2_val = float(l_freq.detach().item())

        else:
            # Clean-room SpidR 2.0 + ReJEPA overflow-safe log-cosh
            assert teacher is not None and predictors is not None and mask_token is not None
            target_layers = tuple(int(i) for i in sub_cfg["target_layers_0idx"])
            with torch.no_grad():
                feats_t, ml_t = teacher.frontend(w1, wlens_d, apply_specaug=False)
                x_t_stem, enc_lens_t = teacher.stem(feats_t, ml_t)
                _, valid_mask_t, t_layers = encode_blocks_custom(teacher, x_t_stem, enc_lens_t, return_layers=target_layers)
                t_normed = {k: F.layer_norm(v.float(), (D,)).detach() for k, v in t_layers.items()}

            feats_s, ml_s = model.frontend(w2, wlens_d, apply_specaug=False)
            x_s_stem, enc_lens_s = model.stem(feats_s, ml_s)
            span_mask = build_span_mask(
                enc_lens_s,
                mask_ratio=float(sub_cfg["mask_ratio"]),
                span_len=int(sub_cfg["mask_span_len"]),
                gen=gen,
                device=device,
            )
            x_masked = torch.where(span_mask.unsqueeze(-1), mask_token.expand_as(x_s_stem), x_s_stem)
            _, valid_mask_s, s_layers = encode_blocks_custom(model, x_masked, enc_lens_s, return_layers=target_layers)

            m_valid = span_mask & valid_mask_s
            layer_losses = []
            for k in target_layers:
                pred_k = F.layer_norm(predictors[str(k)](s_layers[k]).float(), (D,))
                diff = pred_k - t_normed[k]
                lc = log_cosh_safe(diff).mean(dim=-1)  # (B, T)
                if m_valid.any():
                    layer_losses.append(lc[m_valid].mean())
                else:
                    layer_losses.append(lc[valid_mask_s].mean())
            loss = torch.stack(layer_losses).mean()
            aux1_val = float(layer_losses[0].detach().item())
            aux2_val = float(layer_losses[-1].detach().item())

        if torch.isfinite(loss):
            loss.backward()
            mult = cosine_lr_mult(step_idx - 1, total_steps, warmup_steps, min_mult=float(pt_cfg["min_lr_mult"]))
            opt.param_groups[0]["lr"] = float(pt_cfg["lr_muon"]) * mult
            opt.param_groups[1]["lr"] = float(pt_cfg["lr_adamw"]) * mult
            all_tr_params = [p for p in model.parameters() if p.requires_grad] + extra_adamw_params
            torch.nn.utils.clip_grad_norm_(all_tr_params, float(pt_cfg["grad_clip"]))
            opt.step()

            if teacher is not None:
                prog = float(step_idx) / float(max(1, total_steps))
                tau_s = float(sub_cfg["ema_tau_start"])
                tau_e = float(sub_cfg["ema_tau_end"])
                tau = tau_e - 0.5 * (tau_e - tau_s) * (1.0 + math.cos(math.pi * prog))
                with torch.no_grad():
                    for p_t, p_s in zip(teacher.parameters(), model.parameters()):
                        if p_t.is_floating_point():
                            p_t.mul_(tau).add_(p_s.detach(), alpha=1.0 - tau)

            win_loss += float(loss.detach().item())
            win_aux1 += aux1_val
            win_aux2 += aux2_val
            win_cnt += 1
        else:
            print(f"  [WARN] Non-finite pretrain loss at step {step_idx}", flush=True)

        if step_idx % 500 == 0 or step_idx == 1 or step_idx == total_steps:
            dt = max(1e-6, time.perf_counter() - t_win)
            vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
            rec = {
                "step": step_idx,
                "loss": round(win_loss / max(1, win_cnt), 4),
                "aux1": round(win_aux1 / max(1, win_cnt), 4),
                "aux2": round(win_aux2 / max(1, win_cnt), 4),
                "steps_per_sec": round(win_cnt / dt, 2),
                "vram_mib": round(vram, 1),
            }
            loss_hist.append(rec)
            print(
                f"  [PT {arm_name}_s{seed} st {step_idx:4d}/{total_steps}] loss={rec['loss']:.4f} "
                f"aux1={rec['aux1']:.4f} aux2={rec['aux2']:.4f} | {rec['steps_per_sec']:.2f} st/s | vram={vram:.0f}MiB",
                flush=True,
            )
            t_win = time.perf_counter()
            win_loss = win_aux1 = win_aux2 = 0.0
            win_cnt = 0

    elapsed = round(time.perf_counter() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    # Save encoder weights ONLY (stem + blocks + enc_norm)
    # For SpidR 2.0, transfer student encoder (and verify teacher vs student via saved student weights)
    enc_sd = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k.startswith(("stem.", "blocks.", "enc_norm."))
    }
    torch.save({"encoder_state_dict": enc_sd, "arm": arm_name, "seed": seed, "steps": total_steps}, pt_ckpt)
    meta = {
        "arm": arm_name,
        "seed": seed,
        "pretrain_method": method,
        "steps": total_steps,
        "unlabeled_audio_hours_seen": round(total_audio_sec / 3600.0, 2),
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
        "final_loss": loss_hist[-1]["loss"] if loss_hist else None,
        "history": loss_hist,
    }
    pt_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"=== DONE PRETRAIN {arm_name}_s{seed} ({elapsed/60:.1f}m, {meta['unlabeled_audio_hours_seen']}h seen, peakVRAM={peak_vram:.0f}MiB) ===",
        flush=True,
    )
    del model, opt, projector, teacher, predictors, mask_token
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pt_ckpt, meta


# ---------------------------------------------------------------------------
# 3. Pre-FT Diagnostics (2612.26987 Guardrail: erank + Frozen Linear CTC Probe)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_encoder_erank_and_mod(
    model: FastConformerV2ASR,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    feats_list: list[torch.Tensor] = []
    diff_sq_sum = 0.0
    diff_cnt = 0
    tot_var_sum = 0.0
    tot_cnt = 0

    for wav, wav_lens, _, _, _, _ in loader:
        wav = wav.to(device, non_blocking=True)
        wav_lens_d = wav_lens.to(device, non_blocking=True)
        enc, enc_lens, valid_mask = model.encode(wav, wav_lens_d, apply_specaug=False)
        enc_f = enc.float()
        B = enc_f.size(0)
        for b in range(B):
            L = int(enc_lens[b].item())
            if L >= 2:
                h = enc_f[b, :L]
                feats_list.append(h.cpu())
                d = (h[1:] - h[:-1]).pow(2).mean(dim=-1)
                diff_sq_sum += float(d.sum().item())
                diff_cnt += int(L - 1)
                hc = h - h.mean(dim=0, keepdim=True)
                tot_var_sum += float(hc.pow(2).mean(dim=-1).sum().item())
                tot_cnt += L

    H = torch.cat(feats_list, dim=0)  # (N, D)
    # Subsample deterministically to max 20,000 frames for fast exact SVD
    if H.size(0) > 20000:
        stride = H.size(0) // 20000
        H = H[::stride][:20000]
    Hc = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc)
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    erank = float(torch.exp(ent).item())
    temp_mod_ratio = (diff_sq_sum / max(1, diff_cnt)) / max(1e-8, tot_var_sum / max(1, tot_cnt))
    return {
        "n_frames_sampled": int(H.size(0)),
        "erank": round(erank, 2),
        "erank_pct_of_dim": round(100.0 * erank / float(H.size(-1)), 2),
        "temporal_mod_ratio": round(float(temp_mod_ratio), 4),
    }


def run_pre_ft_diagnostics(
    arm: dict,
    seed: int,
    pt_ckpt: Path,
    prereg_5c1: dict,
    root: Path,
    run_dir: Path,
    device: torch.device,
) -> dict:
    """Measure erank + temporal_mod_ratio + 300-step frozen-encoder linear CTC probe (2612.26987 guardrail)."""
    diag_path = run_dir / "pre_ft_diagnostics.json"
    if diag_path.exists():
        print(f"[SKIP PROBE] {arm['name']}_s{seed} already exists -> {diag_path}", flush=True)
        return json.loads(diag_path.read_text(encoding="utf-8"))

    m_cfg = prereg_5c1["model_config"]
    d_cfg = prereg_5c1["pre_ft_diagnostics_2612_26987"]
    ds_cfg = prereg_5c1["datasets"]
    data_dir = root / "data"
    sp = spm.SentencePieceProcessor(model_file=str(root / m_cfg["tokenizer"]))

    cfg = V2Config(
        vocab_size=int(m_cfg["vocab_size"]),
        n_mels=int(m_cfg["n_mels"]),
        stem_channels=int(m_cfg["stem_channels"]),
        d_model=int(m_cfg["d_model"]),
        n_layers=int(m_cfg["n_layers"]),
        n_heads=int(m_cfg["n_heads"]),
        ffn_hidden=int(m_cfg["ffn_hidden"]),
        max_seq_len=int(m_cfg["max_seq_len"]),
        stu_k=int(m_cfg["stu_k"]),
        pred_dim=int(m_cfg["pred_dim"]),
        joint_dim=int(m_cfg["joint_dim"]),
        dropout=0.0,
        grad_checkpoint=False,
        init_seed=seed,
        use_g6_attn_gate=bool(m_cfg["use_g6_attn_gate"]),
        g6_init_bias=float(m_cfg["g6_init_bias"]),
        use_direct_ag=bool(m_cfg["use_direct_ag"]),
    )
    seed_everything(seed)
    model = FastConformerV2ASR(cfg).to(device).eval()
    ck = torch.load(str(pt_ckpt), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["encoder_state_dict"], strict=False)
    assert not unexpected, f"Unexpected keys in encoder_state_dict: {unexpected}"
    # Freeze 100% of encoder!
    for p in model.parameters():
        p.requires_grad_(False)

    val_clean_ds = Gate41ADataset(root / ds_cfg["eval_val_clean_jsonl"], sp, data_dir, target_mode="truecase")
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["eval_val_clean_jsonl"],
        sp,
        data_dir,
        target_mode="truecase",
        speaker_eval_seed=int(ds_cfg["eval_val_spk_seed"]),
    )
    val_clean_loader = DataLoader(
        val_clean_ds,
        batch_sampler=DurationBucketBatchSampler(val_clean_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )
    val_spk_loader = DataLoader(
        val_spk_ds,
        batch_sampler=DurationBucketBatchSampler(val_spk_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )

    erank_clean = compute_encoder_erank_and_mod(model, val_clean_loader, device)
    erank_spk = compute_encoder_erank_and_mod(model, val_spk_loader, device)

    # Train 300-step frozen-encoder linear CTC probe on 40h
    train_ds = Gate41ADataset(root / ds_cfg["finetune_train_jsonl"], sp, data_dir, target_mode="truecase", aug_prob=0.0, seed=seed)
    train_sampler = DurationBucketBatchSampler(
        train_ds.lengths,
        max_batch_sec=float(d_cfg["probe_batch_sec"]),
        max_batch_size=int(d_cfg["probe_max_batch_size"]),
        shuffle=True,
        seed=seed + 777,
    )
    probe_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True).to(device)
    seed_everything(seed + 999)
    nn.init.normal_(probe_head.weight, std=0.02)
    nn.init.zeros_(probe_head.bias)

    probe_steps = int(d_cfg["frozen_linear_ctc_probe_steps"])
    opt = torch.optim.AdamW(probe_head.parameters(), lr=float(d_cfg["probe_lr"]), weight_decay=float(d_cfg["probe_wd"]))

    t0 = time.perf_counter()
    step = 0
    ep = 0
    while step < probe_steps:
        train_sampler.set_epoch(ep)
        loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_hybrid, num_workers=2, pin_memory=(device.type == "cuda"))
        for wav, wav_lens, _, ctc_tgt, tgt_lens, _ in loader:
            if step >= probe_steps:
                break
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
            tgt_lens_l = tgt_lens.long().to(device, non_blocking=True)

            with torch.no_grad():
                enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=False)
            logits = probe_head(enc)
            lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(lp, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="mean", zero_infinity=True)
            if torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                mult = cosine_lr_mult(step, probe_steps, max(1, probe_steps // 10), min_mult=0.05)
                opt.param_groups[0]["lr"] = float(d_cfg["probe_lr"]) * mult
                torch.nn.utils.clip_grad_norm_(probe_head.parameters(), 1.0)
                opt.step()
            step += 1
        ep += 1

    # Evaluate frozen linear CTC probe on val_clean & val_spk
    probe_eval = {}
    probe_head.eval()
    with torch.no_grad():
        for sp_name, ld in [("val_clean", val_clean_loader), ("val_spk", val_spk_loader)]:
            refs, hyps, losses, tlens = [], [], [], []
            for wav, wav_lens, _, ctc_tgt, tgt_lens, raw_texts in ld:
                wav = wav.to(device, non_blocking=True)
                wav_lens_d = wav_lens.to(device, non_blocking=True)
                ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
                tgt_lens_l = tgt_lens.long().to(device, non_blocking=True)
                enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=False)
                logits = probe_head(enc)
                lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
                lvec = F.ctc_loss(lp, ctc_tgt_d, enc_lens, tgt_lens_l, blank=0, reduction="none", zero_infinity=True)
                losses.extend((lvec / tgt_lens_l.float().clamp_min(1.0)).cpu().tolist())
                hyps.extend(ctc_greedy_decode(logits, enc_lens, sp, blank_id=0))
                refs.extend(raw_texts)
                tlens.extend(tgt_lens.tolist())
            s_p, _ = compute_v2_utterance_stats(refs, hyps, losses, tlens)
            probe_eval[sp_name] = s_p

    out = {
        "arm": arm["name"],
        "seed": seed,
        "erank_val_clean": erank_clean,
        "erank_val_spk": erank_spk,
        "frozen_linear_ctc_probe_300st": probe_eval,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    diag_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [PROBE {arm['name']}_s{seed}] erank(clean/spk)={erank_clean['erank']:.1f}/{erank_spk['erank']:.1f} "
        f"modRatio={erank_clean['temporal_mod_ratio']:.3f} | "
        f"LinearCTC-300st: clean_loss={probe_eval['val_clean']['ctc_loss']:.3f} CER={probe_eval['val_clean']['norm_cer_pct']:.1f}% WER={probe_eval['val_clean']['norm_wer_pct']:.1f}% | "
        f"spk_loss={probe_eval['val_spk']['ctc_loss']:.3f} CER={probe_eval['val_spk']['norm_cer_pct']:.1f}% WER={probe_eval['val_spk']['norm_wer_pct']:.1f}%",
        flush=True,
    )
    del model, probe_head, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 4. 40h Labeled Fine-Tuning (Exact Gate 4.1A `41a_g6` Matched Recipe)
# ---------------------------------------------------------------------------

def finetune_and_eval_arm(
    arm: dict,
    seed: int,
    pt_ckpt: Path,
    prereg_5c1: dict,
    root: Path,
    run_dir: Path,
    device: torch.device,
) -> dict:
    arm_name = arm["name"]
    run_id = f"{arm_name}_s{seed}"
    eval_file = run_dir / "eval_results.json"
    if eval_file.exists():
        print(f"[SKIP FT] {run_id} already finished -> {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    m_cfg = prereg_5c1["model_config"]
    tr_cfg = prereg_5c1["finetuning_40h"]
    ds_cfg = prereg_5c1["datasets"]
    data_dir = root / "data"
    sp = spm.SentencePieceProcessor(model_file=str(root / m_cfg["tokenizer"]))

    train_ds = Gate41ADataset(
        root / ds_cfg["finetune_train_jsonl"],
        sp,
        data_dir,
        target_mode="truecase",
        aug_prob=float(tr_cfg["aug_prob"]),
        seed=seed,
    )
    val_clean_ds = Gate41ADataset(root / ds_cfg["eval_val_clean_jsonl"], sp, data_dir, target_mode="truecase")
    val_spk_ds = Gate41ADataset(
        root / ds_cfg["eval_val_clean_jsonl"],
        sp,
        data_dir,
        target_mode="truecase",
        speaker_eval_seed=int(ds_cfg["eval_val_spk_seed"]),
    )
    dev_md_ds = Gate41ADataset(root / ds_cfg["eval_dev_multidomain_jsonl"], sp, data_dir, target_mode="truecase")

    train_sampler = DurationBucketBatchSampler(
        train_ds.lengths,
        max_batch_sec=float(tr_cfg["max_batch_sec"]),
        max_batch_size=int(tr_cfg["max_batch_size"]),
        shuffle=True,
        seed=seed,
    )
    val_clean_loader = DataLoader(
        val_clean_ds,
        batch_sampler=DurationBucketBatchSampler(val_clean_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )
    val_spk_loader = DataLoader(
        val_spk_ds,
        batch_sampler=DurationBucketBatchSampler(val_spk_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )
    dev_md_loader = DataLoader(
        dev_md_ds,
        batch_sampler=DurationBucketBatchSampler(dev_md_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False),
        collate_fn=collate_hybrid,
    )

    cfg = V2Config(
        vocab_size=int(m_cfg["vocab_size"]),
        n_mels=int(m_cfg["n_mels"]),
        stem_channels=int(m_cfg["stem_channels"]),
        d_model=int(m_cfg["d_model"]),
        n_layers=int(m_cfg["n_layers"]),
        n_heads=int(m_cfg["n_heads"]),
        ffn_hidden=int(m_cfg["ffn_hidden"]),
        max_seq_len=int(m_cfg["max_seq_len"]),
        stu_k=int(m_cfg["stu_k"]),
        pred_dim=int(m_cfg["pred_dim"]),
        joint_dim=int(m_cfg["joint_dim"]),
        dropout=float(tr_cfg["dropout"]),
        grad_checkpoint=bool(tr_cfg["grad_checkpoint"]),
        init_seed=seed,
        use_g6_attn_gate=bool(m_cfg["use_g6_attn_gate"]),
        g6_init_bias=float(m_cfg["g6_init_bias"]),
        use_direct_ag=bool(m_cfg["use_direct_ag"]),
        freq_width=int(tr_cfg["freq_width"]),
        time_masks=int(tr_cfg["time_masks"]),
    )

    seed_everything(seed)
    model = FastConformerV2ASR(cfg).to(device)
    # Load pretrained encoder weights (ctc_head, pred_net, joint_net remain exact seed-matched init!)
    if arm["pretrain_method"] != "none":
        ck = torch.load(str(pt_ckpt), map_location="cpu", weights_only=False)
        _, unexpected = model.load_state_dict(ck["encoder_state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys: {unexpected}"
    seed_everything(seed)

    pcounts = model.count_params()
    muon_params, adamw_params = model.split_muon_adamw_params()
    opt = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=float(tr_cfg["lr_muon"]),
        lr_adamw=float(tr_cfg["lr_adamw"]),
        weight_decay=float(tr_cfg["wd"]),
    )
    ema = CPUEma(model, decay=float(tr_cfg["ema_decay"]))

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    ctc_weight = float(tr_cfg["ctc_weight"])
    max_joint_elems = int(tr_cfg["max_joint_elems"])

    total_steps = 0
    for ep in range(epochs):
        train_sampler.set_epoch(ep)
        total_steps += math.ceil(len(train_sampler) / grad_accum)
    warmup_steps = max(1, int(total_steps * float(tr_cfg["warmup_frac"])))

    print(
        f"\n=== 5C.1 FINE-TUNE 40h: {run_id} (pretrain={arm['pretrain_method']}) | {total_steps:,} steps ===",
        flush=True,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    global_step = 0
    history = []

    for ep in range(epochs):
        train_ds.set_epoch(ep)
        train_sampler.set_epoch(ep)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=collate_hybrid,
            num_workers=int(tr_cfg["num_workers"]),
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        micro_in_step = 0
        step_tok_sum = 0
        step_rnnt_sum = 0.0
        step_ctc_sum = 0.0
        win_rnnt = win_ctc = 0.0
        win_steps = 0
        t_win = time.perf_counter()
        batches_in_ep = len(train_sampler)

        for b_idx, (wav, wav_lens, rnnt_tgt, ctc_tgt, tgt_lens, _) in enumerate(train_loader):
            wav = wav.to(device, non_blocking=True)
            wav_lens_d = wav_lens.to(device, non_blocking=True)
            rnnt_tgt_d = rnnt_tgt.to(device, non_blocking=True)
            ctc_tgt_d = ctc_tgt.to(device, non_blocking=True)
            tgt_lens_i32 = tgt_lens.to(device, non_blocking=True)

            spec_gen = torch.Generator(device="cpu")
            spec_gen.manual_seed(seed * 1_000_003 + global_step * 97 + micro_in_step)

            enc, enc_lens, _ = model.encode(wav, wav_lens_d, apply_specaug=True, specaug_gen=spec_gen)
            enc_det = enc.detach().requires_grad_(True)

            ctc_logits = model.ctc_head(enc_det)
            ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
            ctc_loss_sum = F.ctc_loss(
                ctc_lp, ctc_tgt_d, enc_lens, tgt_lens_i32.long(), blank=0, reduction="sum", zero_infinity=True
            )
            finite_ok = bool(torch.isfinite(ctc_loss_sum).item())
            if finite_ok and ctc_weight > 0.0:
                (ctc_weight * ctc_loss_sum).backward()

            B_cur = wav.size(0)
            enc_lens_cpu = enc_lens.cpu().tolist()
            tgt_lens_cpu = tgt_lens.tolist()
            rnnt_sum_val = 0.0
            i = 0
            while i < B_cur and finite_ok:
                j = i + 1
                sub_t, sub_u = enc_lens_cpu[i], tgt_lens_cpu[i]
                while j < B_cur:
                    nt = max(sub_t, enc_lens_cpu[j])
                    nu = max(sub_u, tgt_lens_cpu[j])
                    if (j - i + 1) * nt * (nu + 1) > max_joint_elems:
                        break
                    sub_t, sub_u = nt, nu
                    j += 1
                e_sub = enc_det[i:j, :sub_t].contiguous()
                t_sub = rnnt_tgt_d[i:j, :sub_u].contiguous()
                el_sub = enc_lens[i:j].to(torch.int32).contiguous()
                tl_sub = tgt_lens_i32[i:j].contiguous()
                sos = torch.zeros((j - i, 1), dtype=torch.long, device=device)
                pred_out, _ = model.pred_net(torch.cat([sos, t_sub.long()], dim=1))
                joint_sub = model.joint_net(e_sub, pred_out)
                r_loss = torchaudio.functional.rnnt_loss(joint_sub.float(), t_sub, el_sub, tl_sub, blank=0, reduction="sum")
                if torch.isfinite(r_loss):
                    r_loss.backward()
                    rnnt_sum_val += float(r_loss.detach().item())
                else:
                    finite_ok = False
                del joint_sub, pred_out, r_loss
                i = j

            n_tok = int(tgt_lens_i32.sum().clamp_min(1).item())
            step_start_b = (b_idx // grad_accum) * grad_accum
            micro_in_this_step = min(grad_accum, batches_in_ep - step_start_b)
            is_step_end = (micro_in_step + 1 == micro_in_this_step)

            if finite_ok and enc_det.grad is not None and torch.isfinite(enc_det.grad).all():
                enc.backward(enc_det.grad)
                step_rnnt_sum += rnnt_sum_val
                step_ctc_sum += float(ctc_loss_sum.detach().item())
                step_tok_sum += n_tok
            del enc, enc_det, ctc_logits, ctc_lp, ctc_loss_sum
            micro_in_step += 1

            if is_step_end:
                if step_tok_sum > 0:
                    inv_tok = 1.0 / float(step_tok_sum)
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(inv_tok)
                    mult = cosine_lr_mult(global_step, total_steps, warmup_steps, min_mult=float(tr_cfg["min_lr_mult"]))
                    opt.param_groups[0]["lr"] = float(tr_cfg["lr_muon"]) * mult
                    opt.param_groups[1]["lr"] = float(tr_cfg["lr_adamw"]) * mult
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    ema.update(model, global_step)
                    win_rnnt += step_rnnt_sum * inv_tok
                    win_ctc += step_ctc_sum * inv_tok
                    win_steps += 1
                else:
                    opt.zero_grad(set_to_none=True)

                micro_in_step = 0
                step_tok_sum = 0
                step_rnnt_sum = 0.0
                step_ctc_sum = 0.0

                if global_step % 400 == 0 or global_step == total_steps:
                    dt = max(1e-6, time.perf_counter() - t_win)
                    vram = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
                    print(
                        f"  [FT {run_id} ep {ep+1}/{epochs} st {global_step:4d}/{total_steps}] "
                        f"rnnt={win_rnnt/max(1,win_steps):.3f} ctc={win_ctc/max(1,win_steps):.3f} | "
                        f"{win_steps/dt:.2f} st/s | vram={vram:.0f}MiB",
                        flush=True,
                    )
                    t_win = time.perf_counter()
                    win_rnnt = win_ctc = 0.0
                    win_steps = 0

        bk = ema.swap_into(model)
        vc_ep, _ = evaluate_v2(model, val_clean_loader, sp, device)
        ema.restore(model, bk)
        history.append({"epoch": ep + 1, "step": global_step, "elapsed_sec": round(time.perf_counter() - t0, 1), "val_clean_ema": vc_ep})
        print(
            f"  ==> [{run_id} ep {ep+1}/{epochs} | {history[-1]['elapsed_sec']:.0f}s] "
            f"val_clean EMA: normWER={vc_ep['norm_wer_pct']:.2f}% CER={vc_ep['norm_cer_pct']:.2f}% "
            f"tcWER={vc_ep['tc_wer_pct']:.2f}% punctF1={vc_ep['punct_f1_pct']:.1f}%",
            flush=True,
        )

    # Final EMA evaluation: FP32 + Folded-k63 W4A8
    bk = ema.swap_into(model)
    fp32_eval, fp32_utts = {}, {}
    for sp_name, ld in [("val_clean", val_clean_loader), ("val_spk", val_spk_loader), ("dev_multidomain", dev_md_loader)]:
        s, u = evaluate_v2(model, ld, sp, device)
        fp32_eval[sp_name] = s
        fp32_utts[sp_name] = u

    folded = model.fold_v2_for_export(half_width=int(m_cfg["fold_half_width"])).to(device).eval()
    folded.set_qat(True, default_bits=4)
    w4a8_eval, w4a8_utts = {}, {}
    for sp_name, ld in [("val_clean", val_clean_loader), ("val_spk", val_spk_loader), ("dev_multidomain", dev_md_loader)]:
        s, u = evaluate_v2(folded, ld, sp, device)
        w4a8_eval[sp_name] = s
        w4a8_utts[sp_name] = u

    ema.restore(model, bk)
    elapsed = round(time.perf_counter() - t0, 1)
    vram_peak = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    result = {
        "run_id": run_id,
        "arm": arm_name,
        "pretrain_method": arm["pretrain_method"],
        "seed": seed,
        "params": pcounts,
        "total_steps": global_step,
        "elapsed_sec": elapsed,
        "peak_vram_reserved_mib": vram_peak,
        "fp32": fp32_eval,
        "fold_k63_w4a8": w4a8_eval,
        "w4a8_minus_fp32_norm_wer_pp": {
            k: round(w4a8_eval[k]["norm_wer_pct"] - fp32_eval[k]["norm_wer_pct"], 2)
            for k in ("val_clean", "val_spk", "dev_multidomain")
        },
        "history": history,
    }
    eval_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "fp32_utts.json").write_text(json.dumps(fp32_utts, ensure_ascii=False), encoding="utf-8")
    (run_dir / "w4a8_utts.json").write_text(json.dumps(w4a8_utts, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== DONE FT {run_id} ({elapsed/60:.1f}m, peakVRAM={vram_peak:.0f}MiB) ===\n"
        f"  FP32 : clean={fp32_eval['val_clean']['norm_wer_pct']:.2f}% | spk={fp32_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={fp32_eval['dev_multidomain']['norm_wer_pct']:.2f}%\n"
        f"  W4A8 : clean={w4a8_eval['val_clean']['norm_wer_pct']:.2f}% | spk={w4a8_eval['val_spk']['norm_wer_pct']:.2f}% | devMD={w4a8_eval['dev_multidomain']['norm_wer_pct']:.2f}%",
        flush=True,
    )
    del model, folded, opt, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# 5. Aggregation & 10,000-Resample Paired Cluster Bootstraps
# ---------------------------------------------------------------------------

def aggregate_5c1(prereg_5c1: dict, prereg_sha: str, leakage_audit: dict, root: Path) -> dict:
    arms = [a["name"] for a in prereg_5c1["arms"]]
    seeds = list(prereg_5c1["seeds"])
    runs_dir = root / "phase5" / "runs" / "gate5c"
    out_dir = root / "phase5" / "results_5c"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = ("val_clean", "val_spk", "dev_multidomain")

    per_run, pretrain_meta, probe_meta = {}, {}, {}
    fp32_utts, w4a8_utts = {}, {}

    for arm_name in arms:
        for seed in seeds:
            rid = f"{arm_name}_s{seed}"
            rdir = runs_dir / rid
            per_run[rid] = json.loads((rdir / "eval_results.json").read_text(encoding="utf-8"))
            pretrain_meta[rid] = json.loads((rdir / "pretrain_summary.json").read_text(encoding="utf-8"))
            probe_meta[rid] = json.loads((rdir / "pre_ft_diagnostics.json").read_text(encoding="utf-8"))
            fp32_utts[rid] = json.loads((rdir / "fp32_utts.json").read_text(encoding="utf-8"))
            w4a8_utts[rid] = json.loads((rdir / "w4a8_utts.json").read_text(encoding="utf-8"))

    # Copy compact utterance stats into results_5c/5c1_utts/ so temporary runs/ can be deleted cleanly while keeping audit reproducibility!
    utts_archive = out_dir / "5c1_utts"
    utts_archive.mkdir(parents=True, exist_ok=True)
    for rid in fp32_utts:
        (utts_archive / f"{rid}_fp32_utts.json").write_text(json.dumps(fp32_utts[rid], ensure_ascii=False), encoding="utf-8")
        (utts_archive / f"{rid}_w4a8_utts.json").write_text(json.dumps(w4a8_utts[rid], ensure_ascii=False), encoding="utf-8")

    arm_means = {}
    probe_means = {}
    for arm_name in arms:
        r_list = [per_run[f"{arm_name}_s{s}"] for s in seeds]
        p_list = [probe_meta[f"{arm_name}_s{s}"] for s in seeds]
        pt_list = [pretrain_meta[f"{arm_name}_s{s}"] for s in seeds]

        probe_means[arm_name] = {
            "pretrain_elapsed_sec_mean": round(float(np.mean([x["elapsed_sec"] for x in pt_list])), 1),
            "pretrain_peak_vram_mib_max": round(float(max(x["peak_vram_mib"] for x in pt_list)), 1),
            "erank_val_clean": round(float(np.mean([x["erank_val_clean"]["erank"] for x in p_list])), 2),
            "erank_val_spk": round(float(np.mean([x["erank_val_spk"]["erank"] for x in p_list])), 2),
            "temporal_mod_ratio_clean": round(float(np.mean([x["erank_val_clean"]["temporal_mod_ratio"] for x in p_list])), 4),
            "probe_val_clean_ctc_loss": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_clean"]["ctc_loss"] for x in p_list])), 4),
            "probe_val_clean_wer_pct": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_clean"]["norm_wer_pct"] for x in p_list])), 2),
            "probe_val_clean_cer_pct": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_clean"]["norm_cer_pct"] for x in p_list])), 2),
            "probe_val_spk_ctc_loss": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_spk"]["ctc_loss"] for x in p_list])), 4),
            "probe_val_spk_wer_pct": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_spk"]["norm_wer_pct"] for x in p_list])), 2),
            "probe_val_spk_cer_pct": round(float(np.mean([x["frozen_linear_ctc_probe_300st"]["val_spk"]["norm_cer_pct"] for x in p_list])), 2),
        }

        arm_means[arm_name] = {}
        for prec in ("fp32", "fold_k63_w4a8"):
            arm_means[arm_name][prec] = {}
            for sp_name in splits:
                arm_means[arm_name][prec][sp_name] = {
                    k: round(float(np.mean([r[prec][sp_name][k] for r in r_list])), 2)
                    for k in ("norm_wer_pct", "norm_cer_pct", "tc_wer_pct", "tc_cer_pct", "punct_f1_pct", "case_acc_pct")
                }
            arm_means[arm_name][prec]["mean_3split_norm_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["norm_wer_pct"] for sp in splits])), 2
            )
            arm_means[arm_name][prec]["mean_3split_tc_wer"] = round(
                float(np.mean([arm_means[arm_name][prec][sp]["tc_wer_pct"] for sp in splits])), 2
            )
        arm_means[arm_name]["mean_w4a8_gap_norm_wer_pp"] = round(
            arm_means[arm_name]["fold_k63_w4a8"]["mean_3split_norm_wer"]
            - arm_means[arm_name]["fp32"]["mean_3split_norm_wer"],
            2,
        )

    def _pool(utts_dict, arm_name, split_name):
        out = []
        for s in seeds:
            out.extend(utts_dict[f"{arm_name}_s{s}"][split_name])
        return out

    bootstraps = {}
    for prec_label, udict in [("fp32", fp32_utts), ("fold_k63_w4a8", w4a8_utts)]:
        bootstraps[prec_label] = {}
        for cand in [a for a in arms if a != "5c_scratch"]:
            key = f"{cand}_vs_5c_scratch"
            bootstraps[prec_label][key] = {}
            for sp_name in splits:
                ua = _pool(udict, "5c_scratch", sp_name)
                ub = _pool(udict, cand, sp_name)
                bootstraps[prec_label][key][sp_name] = {
                    "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=10000, seed=2026),
                    "norm_cer": paired_cluster_bootstrap_v2(ua, ub, metric="cer", n_boot=10000, seed=2026),
                    "tc_wer": paired_cluster_bootstrap_v2(ua, ub, metric="tc_wer", n_boot=10000, seed=2026),
                }
            # Pooled 3-split bootstrap across all 2-seed clips
            ua_all = [u for sp in splits for u in _pool(udict, "5c_scratch", sp)]
            ub_all = [u for sp in splits for u in _pool(udict, cand, sp)]
            bootstraps[prec_label][key]["pooled_3split"] = {
                "norm_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="wer", n_boot=10000, seed=2026),
                "tc_wer": paired_cluster_bootstrap_v2(ua_all, ub_all, metric="tc_wer", n_boot=10000, seed=2026),
            }

        # Pairwise E2EWAM vs LeVJEPA bootstrap (tests 2612.26987 hypothesis directly!)
        key_ev = "5c_levjepa_e2ewam_vs_5c_levjepa"
        bootstraps[prec_label][key_ev] = {}
        for sp_name in splits:
            ua = _pool(udict, "5c_levjepa", sp_name)
            ub = _pool(udict, "5c_levjepa_e2ewam", sp_name)
            bootstraps[prec_label][key_ev][sp_name] = {
                "norm_wer": paired_cluster_bootstrap_v2(ua, ub, metric="wer", n_boot=10000, seed=2026),
            }

    best_pt = min(
        [a for a in arms if a != "5c_scratch"],
        key=lambda a: (arm_means[a]["fold_k63_w4a8"]["mean_3split_norm_wer"], arm_means[a]["fp32"]["mean_3split_norm_wer"]),
    )

    agg = {
        "prereg_sha256": prereg_sha,
        "leakage_audit": leakage_audit,
        "best_pretrained_arm": best_pt,
        "pre_ft_probe_means": probe_means,
        "arm_means": arm_means,
        "bootstraps_pooled_10k": bootstraps,
        "per_run_pretrain": pretrain_meta,
        "per_run_probe": probe_meta,
        "per_run_finetune": {rid: {k: v for k, v in r.items() if k != "history"} for rid, r in per_run.items()},
    }
    out_p = out_dir / "speech_jepa_5c1_summary.json"
    out_p.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 5C.1 AGGREGATED SUMMARY SAVED -> {out_p} | Best Pretrained Arm={best_pt} ===", flush=True)
    return agg


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Phase 5 Gate 5C.1: Speech-JEPA Pretraining + Probe + 40h Fine-Tune")
    ap.add_argument("--prereg", type=Path, default=root / "phase5" / "gate5c_prereg.json")
    ap.add_argument("--prereg-sha", type=Path, default=root / "phase5" / "gate5c_prereg.sha256")
    ap.add_argument("--only-arm", type=str, default="")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--stage", type=str, default="all", choices=["all", "pretrain", "probe", "finetune", "aggregate"])
    args = ap.parse_args()

    prereg, sha = verify_prereg_sha256(args.prereg, args.prereg_sha)
    print(f"[5C.1 PREREG VERIFIED] SHA-256 = {sha}", flush=True)
    prereg_5c1 = prereg["subgate_5c1_speech_jepa"]
    ds_cfg = prereg_5c1["datasets"]

    unlabeled_items, leakage_audit = build_unlabeled_index(
        pretrain_jsonl=root / ds_cfg["pretrain_unlabeled_jsonl"],
        excluded_manifests=[root / p for p in ds_cfg["pretrain_excluded_manifests"]],
        data_root=root / "data",
        min_sec=float(ds_cfg["pretrain_min_sec"]),
        max_sec=float(ds_cfg["pretrain_max_sec"]),
    )
    print(
        f"[5C.1 LEAKAGE AUDIT] pool={leakage_audit['unique_valid_unlabeled_clips']:,} clips "
        f"({leakage_audit['total_unlabeled_hours']}h) | excluded_hits_removed={leakage_audit['excluded_hits_removed']} | "
        f"zero_overlap={leakage_audit['verified_zero_overlap_with_all_eval_and_test']} | transcripts_read=False",
        flush=True,
    )

    if args.stage == "aggregate":
        aggregate_5c1(prereg_5c1, sha, leakage_audit, root)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(prereg["hardware"]["cuda_memory_fraction"]), device=0)
        print(f"[CUDA] {torch.cuda.get_device_name(0)} | mem_frac={prereg['hardware']['cuda_memory_fraction']}", flush=True)

    runs_root = root / "phase5" / "runs" / "gate5c"
    for seed in prereg_5c1["seeds"]:
        if args.only_seed and int(seed) != args.only_seed:
            continue
        for arm in prereg_5c1["arms"]:
            if args.only_arm and arm["name"] != args.only_arm:
                continue
            run_dir = runs_root / f"{arm['name']}_s{seed}"
            pt_ckpt = run_dir / "pretrained_encoder.pt"
            if args.stage in ("all", "pretrain"):
                pt_ckpt, _ = pretrain_encoder_arm(arm, int(seed), prereg_5c1, unlabeled_items, run_dir, device)
            if args.stage in ("all", "probe"):
                run_pre_ft_diagnostics(arm, int(seed), pt_ckpt, prereg_5c1, root, run_dir, device)
            if args.stage in ("all", "finetune"):
                finetune_and_eval_arm(arm, int(seed), pt_ckpt, prereg_5c1, root, run_dir, device)

    if args.stage == "all" and not args.only_arm and not args.only_seed:
        aggregate_5c1(prereg_5c1, sha, leakage_audit, root)


if __name__ == "__main__":
    main()
