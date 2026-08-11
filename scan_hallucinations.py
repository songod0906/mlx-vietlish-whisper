#!/usr/bin/env python
"""Scan timestamped .txt transcripts for likely Whisper hallucinations.

Whisper can invent text over silence, music, or noise. This is common
at the start and end of a file, and on long files with quiet stretches.
This script finds three patterns:

  1. Known boilerplate phrases (channel plugs, "subscribe" outros).
     Edit BOILERPLATE_PHRASES for your own language and content.
  2. A run of 4 or more identical words in a row inside one segment.
  3. A long segment (20s or more) with very few words.

This script only reports. It does not edit your files.
Review each hit yourself before removing anything, since some phrases
(for example "theo dõi" in a product-metrics talk) are real content.
"""
import argparse
import glob
import os
import re

BOILERPLATE_PHRASES = [
    "subscribe",
    "hãy subscribe",
    "đăng ký kênh",
    "nhấn chuông",
    "để không bỏ lỡ",
    "cảm ơn các bạn đã theo dõi và hẹn gặp lại",
]


def parse_segments(path):
    segs = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\[([\d:.]+) --> ([\d:.]+)\] (.*)", line)
        if not m:
            continue

        def to_seconds(t):
            h, mn, s = t.split(":")
            return int(h) * 3600 + int(mn) * 60 + float(s)

        segs.append((to_seconds(m[1]), to_seconds(m[2]), m[3].strip()))
    return segs


def scan_file(path):
    hits = []
    segs = parse_segments(path)

    for start, end, text in segs:
        low = text.lower()
        for phrase in BOILERPLATE_PHRASES:
            if phrase in low:
                hits.append(("boilerplate", start, text[:100]))

    for start, end, text in segs:
        words = text.split()
        run = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                run += 1
                if run >= 4:
                    hits.append(("repetition", start, text[:100]))
                    break
            else:
                run = 1

    for i in range(len(segs) - 2):
        if segs[i][2] and segs[i][2] == segs[i + 1][2] == segs[i + 2][2]:
            hits.append(("repeated-segment", segs[i][0], segs[i][2][:80]))

    for start, end, text in segs:
        duration = end - start
        word_count = len(text.split())
        if duration >= 20 and word_count <= 6:
            hits.append(("long-sparse", start, f"({duration:.0f}s) {text}"))

    return hits


def main():
    ap = argparse.ArgumentParser(description="Scan .txt transcripts for likely hallucinations.")
    ap.add_argument("folder", help="folder to search for *.txt transcripts, recursively")
    args = ap.parse_args()

    files = sorted(
        f for f in glob.glob(os.path.join(args.folder, "**", "*.txt"), recursive=True)
        if not f.endswith(".full.txt")
    )
    print(f"Scanning {len(files)} file(s)\n")

    total = 0
    for path in files:
        hits = scan_file(path)
        if not hits:
            continue
        rel = os.path.relpath(path, args.folder)
        print(f"=== {rel} ({len(hits)} hit(s)) ===")
        for kind, ts, snippet in hits:
            print(f"  [{kind}] @ {ts:.0f}s: {snippet}")
        print()
        total += len(hits)

    print(f"Total flagged lines: {total}")
    print("Review each one. Not every hit is a real hallucination.")


if __name__ == "__main__":
    main()
