# mlx-vietlish-whisper

This is a small toolkit for transcription. It runs on Apple Silicon Macs.
It uses `mlx-whisper` with the `large-v3` model. It works well on mixed
Vietnamese and English speech (also called "Vietlish"). It also works on
other languages, since the model itself is multilingual.

The toolkit does not train a new model. It wraps `mlx-whisper` with
settings and scripts that give clean, accurate output on real recordings.

## What it gives you

- A script to transcribe one file.
- A script to transcribe a whole folder of files, with resume support.
- A script to scan the output for likely hallucinations.
- Output in three formats: `.srt`, a timestamped `.txt`, and a plain `.txt`.

## Requirements

- A Mac with Apple Silicon (M1, M2, M3, or M4).
- Python 3.10 or newer.
- `ffmpeg`. Install it with `brew install ffmpeg`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Transcribe one file

```bash
python transcribe.py path/to/audio.mp3
```

This writes `audio.srt`, `audio.txt`, and `audio.full.txt` next to the
input file. To auto-detect the language, do not pass `--language`. To set
it, pass a code, for example `--language vi`.

If a long file repeats the same phrase over and over, add `--no-condition`.
This turns off context carry-over between segments. It often fixes the
repeat.

## Transcribe a folder

```bash
python batch_transcribe.py /path/to/source/folder /path/to/output/folder
```

This walks the source folder. It finds every audio and video file. It
writes matching transcripts into the output folder, in the same folder
structure. If you stop the script and run it again, it skips files that
are already done.

### Run two workers at once

You can split the work across two processes. Point each one at a
different top-level subfolder with `--only`:

```bash
python batch_transcribe.py SRC OUT --only "FolderA||FolderB"
```

On Apple Silicon, the GPU is one shared resource. Two processes do not
give you double speed. In testing, two workers gave about 25% more total
throughput, not 100% more. The gain is real, but modest. Also, if a
worker finishes its own folders and starts walking into a folder the
other worker has not finished yet, it may re-transcribe a file that is
still in progress. This wastes some GPU time, but it does not corrupt
your output — whichever process finishes last simply writes the final
file. Give each worker a folder list with no overlap to avoid this.

## Scan for hallucinations

Whisper can invent text over silence, music, or noise. This often
happens at the very start or end of a file. A common pattern in
Vietnamese audio is a fake "please subscribe to my channel" line, since
the model saw many such lines during training.

```bash
python scan_hallucinations.py /path/to/output/folder
```

This prints every line it flags, with a timestamp and a reason. It does
not change your files. Check each hit by hand. Some flagged phrases are
real content — for example, "theo dõi" often just means "track" or
"monitor" in a normal sentence, not a fake outro. Edit the
`BOILERPLATE_PHRASES` list at the top of the script to match your own
content and language.

## Notes on accuracy

These settings work well in practice:

- Model: `mlx-community/whisper-large-v3-mlx`. This gives the best
  accuracy on code-switched speech among the openly available Whisper
  sizes.
- `condition_on_previous_text=False` on long files. This reduces the
  chance of a runaway repeat loop.
- A temperature fallback ladder and compression-ratio and no-speech
  thresholds. These make Whisper retry a segment at a higher temperature
  if the first pass looks wrong, instead of committing to bad text.

Even with these settings, Whisper can still fail badly on a short,
strange stretch of audio (for example, a music transition). Always run
the hallucination scanner and spot-check the output before you treat a
transcript as final.

## License

MIT. See `LICENSE`.
