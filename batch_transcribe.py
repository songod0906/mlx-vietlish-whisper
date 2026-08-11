#!/usr/bin/env python
"""Batch transcribe every audio/video file under a folder with mlx-whisper.
Mirrors the source folder tree into the output folder.
Safe to stop and restart: finished files are skipped.
"""
import argparse
import os
import subprocess
import sys
import time

import mlx_whisper

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
EXTS = (".mp4", ".mov", ".m4v", ".mp3", ".m4a", ".wav")


def fmt_ts(t, sep=","):
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def log(log_path, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_outputs(segs, full_text, base):
    with open(base + ".srt", "w", encoding="utf-8") as f:
        for i, seg in enumerate(segs, 1):
            f.write(f"{i}\n{fmt_ts(seg['start'])} --> {fmt_ts(seg['end'])}\n{seg['text'].strip()}\n\n")
    with open(base + ".txt", "w", encoding="utf-8") as f:
        for seg in segs:
            f.write(f"[{fmt_ts(seg['start'],'.')} --> {fmt_ts(seg['end'],'.')}] {seg['text'].strip()}\n")
    with open(base + ".full.txt", "w", encoding="utf-8") as f:
        f.write(full_text.strip() + "\n")


def find_files(src_root, only_subfolders=None):
    out = []
    for dirpath, _, files in os.walk(src_root):
        rel_top = os.path.relpath(dirpath, src_root).split(os.sep)[0]
        if only_subfolders and rel_top not in only_subfolders:
            continue
        for fn in sorted(files):
            if fn.lower().endswith(EXTS):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def out_base_for(src_root, out_root, src_path):
    rel = os.path.relpath(src_path, src_root)
    rel_noext = os.path.splitext(rel)[0]
    out_path = os.path.join(out_root, rel_noext)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return out_path


def already_done(base):
    return os.path.exists(base + ".txt") and os.path.getsize(base + ".txt") > 0


def main():
    ap = argparse.ArgumentParser(description="Batch transcribe a folder with mlx-whisper.")
    ap.add_argument("src_root", help="folder to search for audio/video files")
    ap.add_argument("out_root", help="folder to write transcripts into (mirrors src_root)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--language", default=None, help="force a language code. Default: auto-detect")
    ap.add_argument(
        "--only", default=None,
        help="run only on these top-level subfolders, separated by '||'. "
             "Use this to run a second process on a different part of the tree "
             "at the same time. See README for notes on real speedup vs GPU contention.",
    )
    args = ap.parse_args()

    only = set(args.only.split("||")) if args.only else None
    os.makedirs(args.out_root, exist_ok=True)
    log_path = os.path.join(args.out_root, "_progress.log")

    files = find_files(args.src_root, only_subfolders=only)
    log(log_path, f"Found {len(files)} files" + (f" (filtered to: {only})" if only else ""))

    t_start = time.time()
    for idx, src_path in enumerate(files, 1):
        base = out_base_for(args.src_root, args.out_root, src_path)
        rel = os.path.relpath(src_path, args.src_root)

        if already_done(base):
            log(log_path, f"[{idx}/{len(files)}] skip (already done): {rel}")
            continue

        wav_path = base + "__audio.wav"
        t0 = time.time()
        log(log_path, f"[{idx}/{len(files)}] extracting audio: {rel}")
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src_path, "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", wav_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            log(log_path, f"  ffmpeg FAILED for {rel}: {r.stderr[-500:]}")
            continue

        log(log_path, f"[{idx}/{len(files)}] transcribing: {rel}")
        try:
            result = mlx_whisper.transcribe(
                wav_path,
                path_or_hf_repo=args.model,
                language=args.language,
                word_timestamps=False,
                condition_on_previous_text=False,
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                verbose=False,
            )
        except Exception as e:
            log(log_path, f"  transcribe FAILED for {rel}: {e}")
            try:
                os.remove(wav_path)
            except OSError:
                pass
            continue

        segs = result["segments"]
        write_outputs(segs, result["text"], base)
        try:
            os.remove(wav_path)
        except OSError:
            pass

        dt = time.time() - t0
        elapsed_total = time.time() - t_start
        log(
            log_path,
            f"[{idx}/{len(files)}] done: {rel}  lang={result.get('language')}  "
            f"segments={len(segs)}  took={dt/60:.1f}min  total_elapsed={elapsed_total/60:.1f}min",
        )

    log(log_path, f"batch complete: {len(files)} files in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
