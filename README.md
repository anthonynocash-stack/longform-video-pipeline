# Long-form video pipeline

A checkpointed Python orchestration draft for multi-scene videos using ViMax-Agnes for short clips, Kokoro for character dialogue, and FFmpeg for assembly.

## Requirements

- Python 3.11 (the GitHub Actions workflow uses this version)
- FFmpeg and ffprobe
- A valid `AGNES_API_KEY` from Agnes AI
- A machine/runtime with enough time and disk for the requested render

This project is open-source, but Agnes inference uses an upstream service. Its free tier, availability, rate limits, and model terms are controlled by that service. GitHub-hosted runners have no video-generation GPU; long renders may exceed runner time, storage, or artifact limits.

## Run on GitHub Actions

1. In **Settings → Secrets and variables → Actions**, add repository secret `AGNES_API_KEY`.
2. Open **Actions → Render long-form video → Run workflow**.
3. Download `longform-video` from the completed run's artifacts if a render succeeds.

The workflow installs ViMax and the Python dependencies, then runs `pipeline.py --script script.json`. The wrapper calls ViMax’s video generator directly with each authored scene prompt, bypassing ViMax’s story-writing and automatic reference-image stages. It uses CPU PyTorch 2.9.1 because newer builds removed `torch.jit.script`, which Kokoro's current spaCy dependency imports. The `HF_TOKEN` warning from Kokoro is informational; a Hugging Face token is optional for public model downloads.

## Run locally (Ubuntu/Colab)

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg espeak-ng
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/lcy362/vimax-agnes.git vendor/vimax-agnes
python -m pip install -r vendor/vimax-agnes/requirements.txt
export AGNES_API_KEY='your-key'
python pipeline.py --script script.json
```

Never commit the API key. On Windows, install FFmpeg and add it to `PATH`; use a Python 3.11 virtual environment.

## Script format

See `script.json` for the two-character example. Each scene has `id`, `duration_seconds`, `camera`, `action`, `characters`, and `dialogue`. Character entries map a stable Kokoro voice to each speaker. Character reference image paths can be added to ViMax creative configuration when supported by the chosen video workflow.

The pipeline checkpoints downloaded/generated assets under `work/` and writes `output/final.mp4`. Current implementation is experimental: Agnes service errors can still stop a run, visual continuity varies by model, and a full three-hour render has not been validated end to end. Rerunning after a transient failure retries video generation up to three times.
