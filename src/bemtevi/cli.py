"""Command-line interface for Bem-te-vi Brazilian Portuguese edge ASR."""

from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
from pathlib import Path

from bemtevi.runtime import DEFAULT_VARIANT, VARIANTS, BemTeVi, download_weights


def _record_mic_windows(out_wav: Path) -> bool:
    if sys.platform != "win32":
        print("Built-in CLI mic capture uses Windows winmm.dll; on Linux/macOS use `bemtevi web` for browser mic!", flush=True)
        return False
    winmm = ctypes.windll.winmm

    def _mci(cmd: str) -> int:
        buf = ctypes.create_unicode_buffer(256)
        return int(winmm.mciSendStringW(cmd, buf, 255, 0))

    _mci("close rec")
    if _mci("open new type waveaudio alias rec") != 0:
        return False
    _mci("set rec time format ms bitspersample 16 channels 1 samplespersec 16000 bytespersec 32000 alignment 2")
    if _mci("record rec") != 0:
        _mci("close rec")
        return False
    input("  [REC] Speak Portuguese, then press ENTER to stop... ")
    _mci("stop rec")
    err = _mci(f'save rec "{str(out_wav)}"')
    _mci("close rec")
    return err == 0 and out_wav.exists() and out_wav.stat().st_size > 1000


def main() -> None:
    variant_choices = sorted(VARIANTS.keys())
    p = argparse.ArgumentParser(prog="bemtevi", description="Bem-te-vi v2 — On-Device Brazilian Portuguese ASR")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe an audio file (.wav, .flac, .ogg, .mp3)")
    p_tr.add_argument("file", type=str)
    p_tr.add_argument("--variant", default=DEFAULT_VARIANT, choices=variant_choices)
    p_tr.add_argument("--mode", default="auto", choices=["auto", "greedy", "beam", "beam_lm"])
    p_tr.add_argument("--model-dir", default=None)
    p_tr.add_argument("--threads", type=int, default=4)

    p_mic = sub.add_parser("mic", help="Interactive Windows microphone transcription loop")
    p_mic.add_argument("--variant", default=DEFAULT_VARIANT, choices=variant_choices)
    p_mic.add_argument("--mode", default="auto", choices=["auto", "greedy", "beam", "beam_lm"])
    p_mic.add_argument("--model-dir", default=None)
    p_mic.add_argument("--threads", type=int, default=4)

    p_web = sub.add_parser("web", help="Launch local browser microphone & long-form tester")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--variant", default=DEFAULT_VARIANT, choices=variant_choices)
    p_web.add_argument("--model-dir", default=None)
    p_web.add_argument("--threads", type=int, default=4)

    p_dl = sub.add_parser("download", help="Pre-download model weights from Hugging Face")
    p_dl.add_argument("--variant", default=DEFAULT_VARIANT, choices=variant_choices)
    p_dl.add_argument("--local-dir", default=None)

    args = p.parse_args()

    if args.cmd == "download":
        paths = download_weights(local_dir=args.local_dir, variant=args.variant)
        for k, v in paths.items():
            print(f"  {k:10s}: {v} ({v.stat().st_size / (1024**2):.2f} MiB)")
        return

    if args.cmd == "web":
        from bemtevi.web_demo import serve
        serve(host=args.host, port=args.port, model_dir=args.model_dir, variant=args.variant, threads=args.threads)
        return

    asr = BemTeVi(model_dir=args.model_dir, variant=args.variant, threads=args.threads)
    lm_str = f" + {asr.lm_mib:.2f} MiB LM" if asr.lm is not None else " (zero LM)"
    print(f"[bemtevi] Loaded {asr.variant} ({asr.bundle_mib:.2f} MiB ONNX{lm_str}) | mode={args.mode}", flush=True)

    if args.cmd == "transcribe":
        res = asr.transcribe(args.file, mode=args.mode)
        print(
            f"Audio: {res['duration_sec']:.2f}s | Variant: {res['variant']} ({res['mode']}) | "
            f"Chunks: {res['n_chunks']} | Wall: {res['wall_sec']*1000:.0f} ms ({res['xrt']:.1f}x RT)"
        )
        if res["n_chunks"] > 1:
            for ch in res["chunks"]:
                print(f"  [{ch['start_s']:6.2f}s - {ch['end_s']:6.2f}s] {ch['text']}")
        print(f"\n{res['text']}\n")
    elif args.cmd == "mic":
        print(f"=== Bem-te-vi Live Portuguese Mic Mode [{asr.variant}] ('q' + ENTER to quit) ===")
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "take.wav"
            while True:
                ans = input("\nPress ENTER to record (or 'q' to quit): ").strip().lower()
                if ans == "q":
                    break
                wav_p.unlink(missing_ok=True)
                if _record_mic_windows(wav_p):
                    res = asr.transcribe(wav_p, mode=args.mode)
                    print(f"  [{res['duration_sec']:.2f}s -> {res['wall_sec']*1000:.0f} ms | {res['xrt']:.1f}x RT]")
                    print(f"  >> {res['text']}")


if __name__ == "__main__":
    main()
