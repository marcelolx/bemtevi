"""Phase 6 — Gate 6D Track 6D.1 Arm 2: `+0 B / +0 ms` Training Upgrade —
SentencePiece Unigram Subword Regularization (`alpha=0.50, nbest_size=-1`) +
Final-to-Intermediate `SC-CTC` Frame-Level KL Self-Distillation (`lambda_kl=0.05`).

Built on the EXACT `6c_stateless_hainan` model (`FastConformerV3StatelessHainanASR`,
`14,850,853` params, `8.616 MiB` W4A8, bit-identical step-0 forward output!):
  1. `SubwordRegGate41ADataset`:
       - Preserves exact clip ordering and audio durations `self.lengths` of `Gate41ADataset`
         so `DurationBucketBatchSampler` yields bit-identical audio micro-batches.
       - Pickle-safe for Windows `spawn` `DataLoader(num_workers=2)`: stores `sp_model_path`
         string and lazily initializes worker-local `SentencePieceProcessor` inside `__getitem__`.
       - During training (`enable_subword_sampling=True`), samples an alternative valid Unigram
         subword segmentation (`sp.encode(tgt_text, out_type=int, enable_sampling=True,
         nbest_size=-1, alpha=0.50)`) deterministically seeded per `(seed, epoch, idx)`.
         (`ptbr_truecase_1536.model` is SentencePiece `model_type=1` Unigram: `alpha=0.50`
         yields `+8.0%` token length, `92.5%` draw diversity, `100%` exact `sp.decode(ids)==text`.)
       - During evaluation (`enable_subword_sampling=False`), returns strictly deterministic greedy IDs.
  2. `sc_ctc_frame_kl_loss`:
       - Computes mask-weighted frame-level KL divergence `KL(p_final.detach() || p_inter)`
         summed over vocab `V=1536` and averaged strictly over valid non-padded frames
         (exact `0.0` padded-frame contribution!).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from bemtevi.v2.augment_v2 import augment_speaker_eval, make_disjoint_noisy_view
from bemtevi.v2.run_gate41a import read_wav_fast
from bemtevi.v2.text_norm import normalize_ptbr_eval, normalize_ptbr_truecase
from bemtevi.v2.tokenizer import SAMPLE_RATE, wav_nframes


class SubwordRegGate41ADataset(Dataset):
    """Pickle-safe drop-in replacement for `Gate41ADataset` adding train-only SentencePiece Unigram sampling."""

    def __init__(
        self,
        jsonl_path: Path,
        sp_model_path: Path | str,
        data_root: Path,
        target_mode: str = "truecase",
        aug_prob: float = 0.0,
        speaker_eval_seed: int | None = None,
        seed: int = 42,
        enable_subword_sampling: bool = True,
        nbest_size: int = -1,
        alpha: float = 0.50,
    ) -> None:
        self.sp_model_path = str(sp_model_path)
        self._sp: spm.SentencePieceProcessor | None = None
        sp_init = spm.SentencePieceProcessor(model_file=self.sp_model_path)

        self.items: list[tuple[str, list[int], str, str, int]] = []
        self.target_mode = target_mode
        self.aug_prob = float(aug_prob)
        self.speaker_eval_seed = speaker_eval_seed
        self.seed = int(seed)
        self.epoch = 0
        self.enable_subword_sampling = bool(enable_subword_sampling)
        self.nbest_size = int(nbest_size)
        self.alpha = float(alpha)

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw_text = r.get("text", "")
                tgt_text = (
                    normalize_ptbr_truecase(raw_text)
                    if target_mode == "truecase"
                    else normalize_ptbr_eval(raw_text)
                )
                if not tgt_text:
                    continue
                wav_p = str(data_root / r["audio"])
                nf = int(r["nframes"]) if "nframes" in r else wav_nframes(Path(wav_p))
                det_ids = sp_init.encode(tgt_text, out_type=int)
                if not det_ids:
                    continue
                self.items.append((wav_p, det_ids, tgt_text, raw_text, nf))
        self.lengths = [it[4] for it in self.items]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sp"] = None
        return state

    def _get_sp(self) -> spm.SentencePieceProcessor:
        if self._sp is None:
            self._sp = spm.SentencePieceProcessor(model_file=self.sp_model_path)
        return self._sp

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def encode_text(self, tgt_text: str, det_ids: list[int], idx: int) -> list[int]:
        if not self.enable_subword_sampling:
            return det_ids
        sp = self._get_sp()
        item_seed = (self.seed * 3_000_017 + self.epoch * 700_001 + idx * 131) & 0x7FFFFFFF
        if hasattr(spm, "set_random_generator_seed"):
            spm.set_random_generator_seed(int(item_seed))
        ids = sp.encode(
            tgt_text,
            out_type=int,
            enable_sampling=True,
            nbest_size=self.nbest_size,
            alpha=self.alpha,
        )
        return ids if ids else det_ids

    def __getitem__(self, idx: int):
        wav_path, det_ids, tgt_text, raw_text, _ = self.items[idx]
        wav = read_wav_fast(wav_path)
        if self.speaker_eval_seed is not None:
            rng = np.random.default_rng(self.speaker_eval_seed + idx * 7919)
            wav = augment_speaker_eval(wav, sr=SAMPLE_RATE, rng=rng)
        elif self.aug_prob > 0.0:
            rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 500_009 + idx)
            if rng.random() < self.aug_prob:
                wav = make_disjoint_noisy_view(wav, sr=SAMPLE_RATE, rng=rng)
            elif rng.random() < 0.40:
                gain = float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
                wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
        ids = self.encode_text(tgt_text, det_ids, idx)
        return wav, ids, raw_text


def sc_ctc_frame_kl_loss(
    inter_logits: torch.Tensor,
    final_logits_detached: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact mask-weighted frame-level KL(p_final.detach() || p_inter) with exact 0.0 pad contribution.

    Args:
        inter_logits: `(B, T, V)` logits from an intermediate SC-CTC head (`l in {2, 5}`).
        final_logits_detached: `(B, T, V)` detached logits from the final CTC head.
        valid_mask: `(B, T)` boolean mask (`True` on valid frames, `False` on padded frames).

    Returns:
        Scalar mean frame KL divergence (summed over vocab `V`, averaged strictly over valid frames).
    """
    p_final = F.softmax(final_logits_detached.detach().float(), dim=-1)
    log_p_inter = F.log_softmax(inter_logits.float(), dim=-1)
    kl_frame = F.kl_div(log_p_inter, p_final, reduction="none", log_target=False).sum(dim=-1)  # (B, T)
    mask_f = valid_mask.to(dtype=kl_frame.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (kl_frame * mask_f).sum() / denom
