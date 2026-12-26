#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/workspace/bemtevi/src
cd /workspace/bemtevi

echo "=== [1/5] FOLD STU->k63 + ZERO-SHOT ORT EXPORT BASELINE ==="
if [ ! -f /workspace/runs/bemtevi_v2_98m_prod/onnx_zeroshot_report.json ]; then
python3 - << 'PYEOF'
import json
from dataclasses import asdict
from pathlib import Path
import torch, sentencepiece as spm
from torch.utils.data import DataLoader
from bemtevi.v2.model_v2 import FastConformerV2ASR, V2Config
from bemtevi.v2.run_gate41a import Gate41ADataset, DurationBucketBatchSampler, collate_hybrid, evaluate_v2
from bemtevi.v2.train_cloud import WebDatasetTarASR
from bemtevi.v2.mckp_onnx import run_gate41b_mckp

device = torch.device("cuda")
sp = spm.SentencePieceProcessor(model_file="/workspace/bemtevi/phase4/tokenizer/ptbr_truecase_1536.model")
ck = torch.load("/workspace/runs/bemtevi_v2_98m_prod/stage1_best_ema.pt", map_location="cpu", weights_only=False)
cfg = V2Config(**ck["cfg"])
m = FastConformerV2ASR(cfg).to(device)
m.load_state_dict(ck["state_dict"], strict=True)
folded = m.fold_v2_for_export(half_width=31).to(device)
val_ds = Gate41ADataset(Path("/workspace/val_data/val.jsonl"), sp, Path("/workspace/val_data"), target_mode="truecase")
val_loader = DataLoader(val_ds, batch_sampler=DurationBucketBatchSampler(val_ds.lengths, max_batch_sec=64.0, max_batch_size=12, shuffle=False), collate_fn=collate_hybrid)
vs_fold, _ = evaluate_v2(folded, val_loader, sp, device)
print("[FOLDED FP32 VAL]", json.dumps(vs_fold), flush=True)
fold_p = Path("/workspace/runs/bemtevi_v2_98m_prod/stage1_best_folded.pt")
torch.save({"cfg": asdict(folded.cfg), "state_dict": {k: v.detach().cpu() for k, v in folded.state_dict().items()}, "val_summary": vs_fold}, fold_p)

shards = sorted(Path("/workspace/shards").glob("*.tar"))[:8]
calib_ds = WebDatasetTarASR(shards, sp, aug_prob=0.0, seed=42, max_batch_sec=64.0, max_batch_size=8, bucket_buffer=64)
calib_loader = DataLoader(calib_ds, batch_size=None, num_workers=0)
run_gate41b_mckp(
    fold_p,
    Path("/workspace/bemtevi/phase4/tokenizer/ptbr_truecase_1536.model"),
    Path("/workspace/runs/bemtevi_v2_98m_prod/onnx_zeroshot"),
    budget_ratio=0.75,
    threads=8,
    calib_loader=calib_loader,
    val_jsonl=Path("/workspace/val_data/val.jsonl"),
    report_path=Path("/workspace/runs/bemtevi_v2_98m_prod/onnx_zeroshot_report.json"),
)
PYEOF
else
  echo "Skipping [1/5] (already complete)"
fi

echo "=== [2/5] STAGE 3 WER-RL (ISOMuon + MAPO Branch 1 + MaxRL, 100 steps) ==="
if [ ! -f /workspace/runs/bemtevi_v2_98m_stage3_rl/stage3_rl_report.json ]; then
python3 -u -m bemtevi.v2.train_cloud \
  --run-name bemtevi_v2_98m_stage3_rl \
  --stage 3 \
  --init-from /workspace/runs/bemtevi_v2_98m_prod/stage1_best_folded.pt \
  --tar-dir /workspace/shards \
  --val-jsonl /workspace/val_data/val.jsonl \
  --data-dir /workspace/val_data \
  --out-dir /workspace/runs \
  --rl-steps 100 \
  --lr-muon 5.0e-5 --lr-adamw 1.0e-5 \
  --batch-size 8 --max-batch-sec 64 --bucket-buffer 64 --num-workers 2
else
  echo "Skipping [2/5] (already complete)"
fi

BASE_FOR_QAT=$(python3 - << 'PYEOF'
import json
rl = json.load(open("/workspace/runs/bemtevi_v2_98m_stage3_rl/stage3_rl_report.json"))
pre_n = rl["pre_val_clean"]["norm_wer_pct"]
post_n = rl["post_val_clean"]["norm_wer_pct"]
pre_tc = rl["pre_val_clean"]["tc_wer_pct"]
post_tc = rl["post_val_clean"]["tc_wer_pct"]
if (post_n < pre_n and post_tc <= pre_tc + 0.05) or (post_tc < pre_tc and post_n <= pre_n + 0.05):
    print("/workspace/runs/bemtevi_v2_98m_stage3_rl/stage3_rl.pt")
else:
    print("/workspace/runs/bemtevi_v2_98m_prod/stage1_best_folded.pt")
PYEOF
)
echo "=== SELECTED BASE FOR STAGE 2 QAT: $BASE_FOR_QAT ==="

echo "=== [3/5] STAGE 2A: UNIFORM W4A8 QAT (10,000 steps = ~1,630h) ==="
if [ ! -f /workspace/runs/bemtevi_v2_98m_qat_w4a8/RUN_COMPLETE.json ]; then
python3 -u -m bemtevi.v2.train_cloud \
  --run-name bemtevi_v2_98m_qat_w4a8 \
  --stage 2 --uniform-w4-qat \
  --init-from "$BASE_FOR_QAT" \
  --tar-dir /workspace/shards \
  --val-jsonl /workspace/val_data/val.jsonl \
  --data-dir /workspace/val_data \
  --out-dir /workspace/runs \
  --amp bf16 --seed 101 \
  --stage2-epochs 1 --stage2-max-steps 10000 \
  --batch-size 72 --max-batch-sec 384 --max-joint-elems 500000 --grad-accum 2 --bucket-buffer 1024 --num-workers 8 \
  --lr-muon 3.0e-4 --lr-adamw 6.0e-5 --wd 0.005 --warmup-frac 0.05 --dropout 0.03 --ctc-weight 0.3 --aug-prob 0.35 --ema-decay 0.998 \
  --log-every 250 --val-every 2500 --save-every 5000
else
  echo "Skipping [3/5] (already complete)"
fi

echo "=== [4/5] STAGE 2B: {2,4,8}-BIT EXACT DP MCKP QAT (75% budget, 10,000 steps = ~1,630h) ==="
python3 -u -m bemtevi.v2.train_cloud \
  --run-name bemtevi_v2_98m_qat_mckp75 \
  --stage 2 --mckp-budget-ratio 0.75 \
  --init-from "$BASE_FOR_QAT" \
  --tar-dir /workspace/shards \
  --val-jsonl /workspace/val_data/val.jsonl \
  --data-dir /workspace/val_data \
  --out-dir /workspace/runs \
  --amp bf16 --seed 102 \
  --stage2-epochs 1 --stage2-max-steps 10000 \
  --batch-size 72 --max-batch-sec 384 --max-joint-elems 500000 --grad-accum 2 --bucket-buffer 1024 --num-workers 8 \
  --lr-muon 4.0e-4 --lr-adamw 8.0e-5 --wd 0.005 --warmup-frac 0.05 --dropout 0.03 --ctc-weight 0.3 --aug-prob 0.35 --ema-decay 0.998 \
  --log-every 250 --val-every 2500 --save-every 5000

echo "=== [5/5] FINAL REAL BINARY ORT 1.32.0 EXPORT FOR BOTH QAT CHAMPIONS ==="
python3 - << 'PYEOF'
import json
from pathlib import Path
from bemtevi.v2.mckp_onnx import run_gate41b_mckp

tok = Path("/workspace/bemtevi/phase4/tokenizer/ptbr_truecase_1536.model")
val_j = Path("/workspace/val_data/val.jsonl")

w4_dir = Path("/workspace/runs/bemtevi_v2_98m_qat_w4a8")
w4_ckpt = w4_dir / "stage2_qat_best_ema.pt"
if not w4_ckpt.exists():
    w4_ckpt = w4_dir / "stage2_qat_ema.pt"
w4_bmap = json.loads((w4_dir / "stage2_mckp_bits.json").read_text())["bit_map"]
run_gate41b_mckp(
    w4_ckpt, tok, w4_dir / "onnx_final", budget_ratio=1.0, threads=8,
    val_jsonl=val_j, report_path=w4_dir / "onnx_final_report.json", bit_map_override=w4_bmap,
)

mc_dir = Path("/workspace/runs/bemtevi_v2_98m_qat_mckp75")
mc_ckpt = mc_dir / "stage2_qat_best_ema.pt"
if not mc_ckpt.exists():
    mc_ckpt = mc_dir / "stage2_qat_ema.pt"
mc_bmap = json.loads((mc_dir / "stage2_mckp_bits.json").read_text())["bit_map"]
run_gate41b_mckp(
    mc_ckpt, tok, mc_dir / "onnx_final", budget_ratio=0.75, threads=8,
    val_jsonl=val_j, report_path=mc_dir / "onnx_final_report.json", bit_map_override=mc_bmap,
)
print("=== ALL_42DE_COMPLETE ===", flush=True)
PYEOF
