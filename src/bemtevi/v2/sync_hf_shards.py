"""Parallel HF WebDataset shard downloader + private val_bundle pack/unpack helper for Runpod Step 4.2B-E."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download


def download_shards(hf_repo: str, out_dir: Path, workers: int = 16, max_shards: int = 0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(hf_repo, repo_type="dataset")
        if f.startswith("shards/") and f.endswith(".tar")
    )
    if max_shards > 0:
        files = files[:max_shards]

    todo = []
    skipped = 0
    for rel in files:
        dest = out_dir / Path(rel).name
        if dest.exists() and dest.stat().st_size > 1024:
            skipped += 1
        else:
            todo.append(rel)

    print(f"[sync] Found {len(files)} shards in hf://{hf_repo} ({skipped} cached, {len(todo)} to download)", flush=True)
    t0 = time.perf_counter()
    done = 0
    tot_bytes = 0

    def _fetch(rel: str) -> tuple[str, int]:
        for attempt in range(4):
            try:
                p = Path(
                    hf_hub_download(
                        repo_id=hf_repo,
                        filename=rel,
                        repo_type="dataset",
                        local_dir=str(out_dir.parent / "_hf_dl_tmp"),
                    )
                )
                dest = out_dir / Path(rel).name
                sz = p.stat().st_size
                p.replace(dest)
                return dest.name, sz
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Unreachable for {rel}")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_fetch, rel) for rel in todo]
        for fut in as_completed(futs):
            name, sz = fut.result()
            done += 1
            tot_bytes += sz
            if done % 25 == 0 or done == len(todo):
                el = max(1e-3, time.perf_counter() - t0)
                mbps = (tot_bytes / (1024**2)) / el
                print(f"[sync] {done}/{len(todo)} shards ({tot_bytes/(1024**3):.2f} GiB @ {mbps:.1f} MiB/s)", flush=True)

    return {"total_shards": len(files), "downloaded": done, "skipped": skipped, "gib": round(tot_bytes / (1024**3), 3)}


def pack_val_bundle(data_dir: Path, out_tar: Path, hf_ckpt_repo: str = "") -> dict:
    """Pack ONLY val.jsonl (385 clips, bit-exact PCM16 WAV in tar.gz); NEVER packs fleurs_test or cv_test."""
    val_jsonl = data_dir / "val.jsonl"
    assert val_jsonl.exists(), f"Missing {val_jsonl}"
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    new_lines: list[str] = []
    mode = "w:gz" if out_tar.name.endswith(".gz") else "w"
    with tarfile.open(out_tar, mode) as tf:
        with val_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                src_wav = data_dir / r["audio"]
                rel_wav = f"val_audio/val_{idx:05d}.wav"
                tf.add(src_wav, arcname=rel_wav)
                r2 = dict(r)
                r2["audio"] = rel_wav
                new_lines.append(json.dumps(r2, ensure_ascii=False))
        manifest_b = ("\n".join(new_lines) + "\n").encode("utf-8")
        ti_m = tarfile.TarInfo(name="val.jsonl")
        ti_m.size = len(manifest_b)
        tf.addfile(ti_m, io.BytesIO(manifest_b))

    size_mib = round(out_tar.stat().st_size / (1024**2), 2)
    uploaded = False
    if hf_ckpt_repo:
        api = HfApi()
        api.create_repo(repo_id=hf_ckpt_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(out_tar), path_in_repo=f"eval/{out_tar.name}", repo_id=hf_ckpt_repo, repo_type="model")
        uploaded = True
    return {"clips": len(new_lines), "size_mib": size_mib, "tar": str(out_tar), "uploaded_hf": uploaded}


def unpack_val_bundle(hf_ckpt_repo: str, out_dir: Path, filename: str = "eval/val_bundle.tar.gz") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_p = Path(hf_hub_download(repo_id=hf_ckpt_repo, filename=filename, repo_type="model"))
    with tarfile.open(tar_p, "r:*") as tf:
        tf.extractall(out_dir, filter="data")
    val_j = out_dir / "val.jsonl"
    assert val_j.exists(), f"Missing {val_j} after unpack"
    return val_j


def main() -> None:
    ap = argparse.ArgumentParser(description="HF shard sync + private val_bundle helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download-shards")
    p_dl.add_argument("--hf-repo", type=str, required=True)
    p_dl.add_argument("--out-dir", type=Path, required=True)
    p_dl.add_argument("--workers", type=int, default=16)
    p_dl.add_argument("--max-shards", type=int, default=0)

    p_pk = sub.add_parser("pack-val")
    p_pk.add_argument("--data-dir", type=Path, required=True)
    p_pk.add_argument("--out-tar", type=Path, required=True)
    p_pk.add_argument("--hf-ckpt-repo", type=str, default="")

    p_up = sub.add_parser("unpack-val")
    p_up.add_argument("--hf-ckpt-repo", type=str, required=True)
    p_up.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "download-shards":
        print(json.dumps(download_shards(args.hf_repo, args.out_dir, args.workers, args.max_shards), indent=2))
    elif args.cmd == "pack-val":
        print(json.dumps(pack_val_bundle(args.data_dir, args.out_tar, args.hf_ckpt_repo), indent=2))
    elif args.cmd == "unpack-val":
        print(str(unpack_val_bundle(args.hf_ckpt_repo, args.out_dir)))


if __name__ == "__main__":
    main()
