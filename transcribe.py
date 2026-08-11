#!/usr/bin/env python
"""Transcribe one audio or video file with mlx-whisper.
Writes an .srt file, a timestamped .txt file, and a plain .full.txt file.
"""
import argparse
import os
import subprocess
import time

import mlx_whisper

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"


def fmt_ts(t, sep=","):
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def extract_audio(src_path, wav_path):
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", src_path,
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-500:]}")


def write_srt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{fmt_ts(seg['start'])} --> {fmt_ts(seg['end'])}\n")
            f.write(seg["text"].strip() + "\n\n")


def write_txt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            start = fmt_ts(seg["start"], sep=".")
            end = fmt_ts(seg["end"], sep=".")
            f.write(f"[{start} --> {end}] {seg['text'].strip()}\n")


def transcribe_file(input_path, out_base, model, language, no_condition, word_timestamps):
    tmp_wav = out_base + "__audio.wav"
    extract_audio(input_path, tmp_wav)

    result = mlx_whisper.transcribe(
        tmp_wav,
        path_or_hf_repo=model,
        language=language,
        word_timestamps=word_timestamps,
        condition_on_previous_text=not no_condition,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold=2.4,
        no_speech_threshold=0.6,
        verbose=False,
    )

    os.remove(tmp_wav)

    segs = result["segments"]
    write_srt(segs, out_base + ".srt")
    write_txt(segs, out_base + ".txt")
    with open(out_base + ".full.txt", "w", encoding="utf-8") as f:
        f.write(result["text"].strip() + "\n")

    return result, segs


def main():
    ap = argparse.ArgumentParser(description="Transcribe one file with mlx-whisper.")
    ap.add_argument("input", help="path to an audio or video file")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="mlx-whisper model repo")
    ap.add_argument("--language", default=None, help="force a language code, e.g. vi. Default: auto-detect")
    ap.add_argument("--out", default=None, help="output basename (no extension). Default: same as input")
    ap.add_argument("--word-timestamps", action="store_true")
    ap.add_argument(
        "--no-condition", action="store_true",
        help="turn off condition_on_previous_text. This can reduce runaway repetition on long files.",
    )
    args = ap.parse_args()

    out_base = args.out or os.path.splitext(args.input)[0]
    t0 = time.time()
    print(f"[+] Model: {args.model}  |  Language: {args.language or 'auto'}")

    result, segs = transcribe_file(
        args.input, out_base, args.model, args.language, args.no_condition, args.word_timestamps
    )

    dt = time.time() - t0
    print(f"[+] Detected language: {result.get('language')}")
    print(f"[+] {len(segs)} segments. Wrote {out_base}.srt / .txt / .full.txt")
    print(f"[+] Elapsed: {dt/60:.1f} min")


if __name__ == "__main__":
    main()
