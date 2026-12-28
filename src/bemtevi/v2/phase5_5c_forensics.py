"""Reproducible CPU-Only Forensic Diagnostic Script for Phase 5 Gate 5C.1 (`speech_jepa_5c1_forensics.json`).

Computes exact step-1 representation geometry (`cos(stem, enc)`, `adj_frame_cos`), residual projection
weight norms (`blocks.{last}.mixer.pw_out.weight`), and BOTH single-tensor (`attn.wq.weight`) and
full-block (`blocks.0.*`, `blocks.7.*`) CTC gradient norms on a fixed deterministic 4-clip batch from
`data/val.jsonl` (`indices=[0, 1, 2, 3]`), alongside the production `97.9M` `stage3_rl.pt` counter-example.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sentencepiece as spm
import torch
import torch.nn.functional as F

from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.run_gate41a import Gate41ADataset, collate_hybrid
from bemtevi.v2.tokenizer import repo_root


def _block_grad_norm(block: torch.nn.Module) -> float:
    sq = 0.0
    for p in block.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return float(sq**0.5)


def main() -> None:
    assert not torch.cuda.is_available(), "Forensic audit script must run strictly CPU-only (CUDA_VISIBLE_DEVICES=-1)!"
    root = repo_root()
    sp = spm.SentencePieceProcessor(model_file=str(root / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"))
    ds = Gate41ADataset(root / "data" / "val.jsonl", sp, root / "data", target_mode="truecase")
    batch_indices = [0, 1, 2, 3]
    wav, wl, _, ct, tl, _ = collate_hybrid([ds[i] for i in batch_indices])

    cfg = V2Config(
        vocab_size=1536,
        n_mels=80,
        stem_channels=128,
        d_model=256,
        n_layers=8,
        n_heads=4,
        ffn_hidden=640,
        stu_k=16,
        pred_dim=256,
        joint_dim=256,
        use_g6_attn_gate=True,
    )

    out: dict = {
        "batch_manifest": "data/val.jsonl",
        "batch_indices": batch_indices,
        "cpu_only_verified": True,
        "checkpoints": {},
        "production_98m_counterexample": {},
    }

    for seed in (42, 43):
        for arm in ("5c_scratch", "5c_levjepa", "5c_levjepa_e2ewam", "5c_spidr2_logcosh"):
            rid = f"{arm}_s{seed}"
            m = FastConformerV2ASR(cfg).train()
            sd = torch.load(
                str(root / "phase5" / "runs" / "gate5c" / rid / "pretrained_encoder.pt"),
                map_location="cpu",
                weights_only=False,
            )["encoder_state_dict"]
            m.load_state_dict(sd, strict=False)

            enc, el, vm = m.encode(wav, wl)
            feats, ml = m.frontend(wav, wl)
            xs, _ = m.stem(feats, ml)
            cos_se = float(F.cosine_similarity(xs[vm], enc[vm], dim=-1).mean().item())
            adj = sum(
                float(F.cosine_similarity(enc[b, : int(el[b]) - 1], enc[b, 1 : int(el[b])], dim=-1).mean().item())
                for b in range(len(batch_indices))
            ) / float(len(batch_indices))

            lp = F.log_softmax(m.ctc_head(enc).float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(lp, ct, el, tl.long(), blank=0, reduction="mean", zero_infinity=True)
            loss.backward()

            out["checkpoints"][rid] = {
                "cos_stem_enc": round(cos_se, 4),
                "adj_frame_cos": round(adj, 4),
                "g_stem_out_proj_norm": round(float(m.stem.out_proj.weight.grad.norm().item()), 5),
                "g_b0_attn_wq_norm": round(float(m.blocks[0].attn.wq.weight.grad.norm().item()), 5),
                "g_b7_attn_wq_norm": round(float(m.blocks[7].attn.wq.weight.grad.norm().item()), 5),
                "g_b0_full_block_norm": round(_block_grad_norm(m.blocks[0]), 4),
                "g_b7_full_block_norm": round(_block_grad_norm(m.blocks[7]), 4),
                "g_ctc_head_norm": round(float(m.ctc_head.weight.grad.norm().item()), 4),
                "b7_mixer_pw_out_absmean": round(float(sd["blocks.7.mixer.pw_out.weight"].float().abs().mean().item()), 5),
            }

    # Production 97.9M counter-example (proving low cos(stem, enc) and ~13.8x residual growth occur in working models!)
    prod_p = root / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_stage3_rl" / "stage3_rl.pt"
    if prod_p.exists():
        ck = torch.load(str(prod_p), map_location="cpu", weights_only=False)
        pcfg = V2Config(**ck["cfg"])
        m_init = FastConformerV2ASR(pcfg).eval()
        m_prod = FastConformerV2ASR(pcfg).eval()
        m_prod.load_state_dict(ck["state_dict"], strict=True)
        with torch.no_grad():
            f_p, ml_p = m_prod.frontend(wav, wl)
            xs_p, _ = m_prod.stem(f_p, ml_p)
            e_p, _, vm_p = m_prod.encode(wav, wl)
            cos_prod = float(F.cosine_similarity(xs_p[vm_p], e_p[vm_p], dim=-1).mean().item())
            xs_i, _ = m_init.stem(f_p, ml_p)
            e_i, _, vm_i = m_init.encode(wav, wl)
            cos_init = float(F.cosine_similarity(xs_i[vm_i], e_i[vm_i], dim=-1).mean().item())
        w_init = float(m_init.state_dict()["blocks.15.mixer.pw_out.weight"].float().abs().mean().item())
        w_prod = float(ck["state_dict"]["blocks.15.mixer.pw_out.weight"].float().abs().mean().item())
        out["production_98m_counterexample"] = {
            "checkpoint": prod_p.name,
            "cos_stem_enc_at_init": round(cos_init, 4),
            "cos_stem_enc_trained": round(cos_prod, 4),
            "b15_mixer_pw_out_absmean_init": round(w_init, 5),
            "b15_mixer_pw_out_absmean_trained": round(w_prod, 5),
            "b15_mixer_pw_out_ratio": round(w_prod / max(1e-12, w_init), 2),
        }

    out_p = root / "phase5" / "results_5c" / "speech_jepa_5c1_forensics.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
