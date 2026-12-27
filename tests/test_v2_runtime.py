"""End-to-end local verification for Bem-te-vi v2 runtime, CLI, web API, and v1 backwards compatibility."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

from bemtevi import BemTeVi, __version__
from bemtevi.lm import SubwordNgramLM
from bemtevi.v2.eval_blind_v2 import V2FastORT
from bemtevi.v2.run_gate41a import read_wav_fast

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TOK_V2 = ROOT / "phase4" / "tokenizer" / "ptbr_truecase_1536.model"
MCKP_DIR = ROOT / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_mckp75" / "onnx_final"
W4A8_DIR = ROOT / "phase4" / "ckpts_v2" / "runs" / "bemtevi_v2_98m_qat_w4a8" / "onnx_final"


def _load_sample_fleurs(n: int = 5) -> list[tuple[Path, np.ndarray, str]]:
    rows = []
    with (DATA_DIR / "fleurs_test.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p = DATA_DIR / r["audio"]
            w = read_wav_fast(str(p))
            rows.append((p, w, r["text"]))
            if len(rows) >= n:
                break
    return rows


def test_version_and_lm_roundtrip() -> None:
    assert __version__ == "2.0.1"
    with tempfile.TemporaryDirectory() as td:
        for vocab in (1024, 1536):
            lm = SubwordNgramLM(
                order=4,
                vocab_size=vocab,
                ngram_lp=[{(1, 2): -1.25}, {(0, 1, 2): -0.75}, {(0, 0, 1, 2): -0.5}],
                backoff_lw=[{(1,): -0.4}, {(0, 1): -0.3}, {(0, 0, 1): -0.2}],
            )
            p = lm.save(Path(td) / f"lm_{vocab}.bin.gz")
            lm2 = SubwordNgramLM.load(p)
            assert lm2.vocab_size == vocab
            assert lm2.eos_id == vocab
            assert abs(lm2.score_next((1,), 2) - lm.score_next((1,), 2)) < 1e-2
    print("[PASS] version & SubwordNgramLM roundtrip (1024 & 1536 vocab)")


def test_v2_mckp75_parity_and_modes() -> None:
    samples = _load_sample_fleurs(5)
    asr = BemTeVi(model_dir=MCKP_DIR, variant="mckp75", threads=4, load_lm=False)
    ref_ort = V2FastORT(
        MCKP_DIR / "encoder_mckp248.onnx",
        MCKP_DIR / "decoder_step_w4a8.onnx",
        MCKP_DIR / "joint_out_w4a8.onnx",
        TOK_V2,
        pred_dim=384,
        threads=4,
    )
    assert abs(asr.bundle_mib - 43.35) < 0.05, f"Unexpected bundle_mib: {asr.bundle_mib}"
    assert asr.decoder.pred_dim == 384
    assert asr.decoder.joint_dim == 384
    assert asr.decoder.eos_id == 1536

    for p, wav, ref_txt in samples:
        out = asr.transcribe(wav, mode="auto")
        ref_out = ref_ort.transcribe_array(wav)
        assert out["mode"] == "greedy"
        assert out["text"] == ref_out, f"Parity mismatch!\n  BemTeVi : {out['text']}\n  V2Fast  : {ref_out}"
        assert any(c.isupper() for c in out["text"]), f"Expected true-case output: {out['text']}"

    # Verify Beam4 mode runs cleanly
    beam_out = asr.transcribe(samples[0][1], mode="beam")
    assert beam_out["mode"] == "beam" and len(beam_out["text"]) > 5

    # Verify pause-aware long-form chunking (>20s audio)
    long_wav = np.concatenate([samples[0][1], np.zeros(16000, dtype=np.float32), samples[1][1], np.zeros(16000, dtype=np.float32), samples[2][1]])
    long_out = asr.transcribe(long_wav, mode="greedy")
    assert long_out["n_chunks"] >= 2, f"Expected >=2 chunks for {long_out['duration_sec']}s audio"
    assert len(long_out["chunks"]) == long_out["n_chunks"]
    print(f"[PASS] v2 mckp75 5/5 bit-exact parity, beam4, and long-form chunking ({long_out['n_chunks']} chunks for {long_out['duration_sec']}s)")


def test_v2_w4a8() -> None:
    samples = _load_sample_fleurs(2)
    asr = BemTeVi(model_dir=W4A8_DIR, variant="w4a8", threads=4, load_lm=False)
    assert abs(asr.bundle_mib - 55.23) < 0.05, f"Unexpected w4a8 bundle_mib: {asr.bundle_mib}"
    out = asr.transcribe(samples[0][1])
    assert out["variant"] == "w4a8" and len(out["text"]) > 10
    print(f"[PASS] v2 w4a8 ({asr.bundle_mib} MiB): {out['text'][:80]}")


def test_v1_backwards_compat() -> None:
    samples = _load_sample_fleurs(1)
    asr = BemTeVi(variant="v1", threads=4, load_lm=True)
    assert asr.variant == "v1"
    assert asr.decoder.pred_dim == 512
    assert asr.lm is not None and asr.lm.vocab_size == 1024
    out = asr.transcribe(samples[0][1], mode="beam_lm")
    assert out["mode"] == "beam_lm" and len(out["text"]) > 10
    print(f"[PASS] v1 backwards compat ({asr.bundle_mib} + {asr.lm_mib} MiB LM): {out['text'][:80]}")


def test_cli_and_web_api() -> None:
    samples = _load_sample_fleurs(1)
    wav_p = samples[0][0]
    proc = subprocess.run(
        [sys.executable, "-m", "bemtevi.cli", "transcribe", str(wav_p), "--variant", "mckp75", "--model-dir", str(MCKP_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Variant: mckp75 (greedy)" in proc.stdout, proc.stdout
    print("[PASS] CLI `bemtevi transcribe --variant mckp75`")

    import bemtevi.web_demo as wd
    wd._ASR = BemTeVi(model_dir=MCKP_DIR, variant="mckp75", threads=4, load_lm=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), wd._Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as r:
            h = json.loads(r.read().decode("utf-8"))
            assert h["ok"] is True and h["variant"] == "mckp75"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            html = r.read().decode("utf-8")
            assert "43.35 MiB" in html and "MCKP" in html
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "clip.wav"
            sf.write(tmp_wav, samples[0][1], 16000)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/transcribe?mode=auto&base=0",
                data=tmp_wav.read_bytes(),
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                out = json.loads(r.read().decode("utf-8"))
                assert len(out["results"]) == 1 and len(out["results"][0]["text"]) > 10
                print(f"[PASS] Web HTTP API /api/health, /, /api/transcribe -> {out['results'][0]['text'][:70]}")
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    test_version_and_lm_roundtrip()
    test_v2_mckp75_parity_and_modes()
    test_v2_w4a8()
    test_v1_backwards_compat()
    test_cli_and_web_api()
    print("\nALL V2 RUNTIME / CLI / WEB / V1 COMPAT TESTS PASSED!")
