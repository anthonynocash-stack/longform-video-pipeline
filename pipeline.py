#!/usr/bin/env python3
"""Checkpointed script-to-video pipeline using ViMax-Agnes, Kokoro and FFmpeg."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    )
    return max(0.1, float(out.strip()))


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value)


def save_manifest(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def format_srt_stamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1_000)
    return f"{h:02}:{m:02}:{sec:02},{ms:03}"


def parse_srt_stamp(value: str) -> float:
    hh, mm, rest = value.strip().split(":")
    ss, ms = rest.split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def load_tts_pipelines() -> dict[str, object]:
    try:
        import torch  # noqa: F401
        from kokoro import KPipeline
    except ImportError as e:
        raise RuntimeError("Install Kokoro and its documented runtime dependencies first.") from e
    # Load American ('a') and British ('b') pipelines so matching voices use matching G2P.
    return {
        "a": KPipeline(lang_code="a"),
        "b": KPipeline(lang_code="b"),
    }


def synthesize(pipelines: dict[str, object], text: str, voice: str, output: Path) -> None:
    import numpy as np
    import soundfile as sf

    lang_key = "b" if voice.startswith("b") else "a"
    pipe = pipelines[lang_key]
    chunks = []
    for _, _, audio in pipe(text, voice=voice, speed=1.0):  # type: ignore[operator]
        if audio is not None:
            chunks.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
    if not chunks:
        raise RuntimeError(f"Kokoro returned no audio for: {text[:60]}")
    sf.write(str(output), np.concatenate(chunks), 24000)


def scene_target_duration(scene: dict) -> float:
    raw = scene.get("duration_seconds", scene.get("clip_duration_sec", 8))
    return float(raw)


def character_desc(char_cfg: dict) -> str:
    return str(char_cfg.get("description") or char_cfg.get("visual_lock") or "")


def make_scene_audio(
    tts_pipelines: dict[str, object],
    scene: dict,
    characters: dict,
    target: Path,
    dialogue_dir: Path,
    srt_lines: list[str],
    start_time: float,
) -> float:
    lines = scene.get("dialogue", [])
    target_dur = scene_target_duration(scene)
    if isinstance(lines, str) and lines.strip():
        lines = [{"speaker": scene.get("speaker", next(iter(characters))), "text": lines.strip()}]

    rendered: list[tuple[Path, float, float, str, str]] = []
    elapsed = 0.0
    for index, line in enumerate(lines):
        speaker = line["speaker"]
        if speaker not in characters:
            raise ValueError(f"Unknown speaker {speaker!r}")
        wav = dialogue_dir / f"{safe_id(scene['id'])}_{index:03}.wav"
        if not wav.exists():
            synthesize(tts_pipelines, line["text"], characters[speaker]["kokoro_voice"], wav)
        duration = ffprobe_duration(wav)
        rendered.append((wav, elapsed, duration, speaker, line["text"]))
        elapsed += duration + 0.25

    if not rendered:
        run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=24000:cl=stereo",
                "-t",
                str(target_dur),
                "-c:a",
                "pcm_s16le",
                str(target),
            ]
        )
        return target_dur

    inputs: list[str] = []
    filters: list[str] = []
    for i, (wav, delay, _, _, _) in enumerate(rendered):
        inputs += ["-i", str(wav)]
        delay_ms = int(round(delay * 1000))
        filters.append(
            f"[{i}:a]adelay={delay_ms}|{delay_ms},aformat=sample_rates=24000:channel_layouts=stereo[a{i}]"
        )
    labels = "".join(f"[a{i}]" for i in range(len(rendered)))
    filters.append(f"{labels}amix=inputs={len(rendered)}:duration=longest:normalize=0[out]")
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-c:a", "pcm_s16le", str(target)])

    for _, delay, dur, speaker, text in rendered:
        begin = start_time + delay
        end = begin + dur
        srt_lines.append(
            f"{len(srt_lines) + 1}\n{format_srt_stamp(begin)} --> {format_srt_stamp(end)}\n{speaker}: {text}\n"
        )

    return max(target_dur, elapsed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="script.json")
    ap.add_argument("--work", default="work")
    ap.add_argument("--output", default="output/final.mp4")
    ap.add_argument("--vimax", default="vendor/vimax-agnes")
    args = ap.parse_args()

    if not os.getenv("AGNES_API_KEY"):
        raise SystemExit("Set AGNES_API_KEY to a valid Agnes API key.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("Install FFmpeg and ensure ffmpeg/ffprobe are on PATH.")

    spec = json.loads(Path(args.script).read_text(encoding="utf-8"))
    work = Path(args.work)
    clips = work / "clips"
    audio = work / "audio"
    dialogue = work / "dialogue"
    for d in (clips, audio, dialogue):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = work / "manifest.json"
    state = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"scenes": {}}

    repo = Path(args.vimax).resolve()
    if not (repo / "pipelines" / "idea2video_pipeline.py").exists():
        raise SystemExit(f"ViMax repository missing at {repo}; clone https://github.com/lcy362/vimax-agnes.git there.")

    sys.path.insert(0, str(repo))
    from pipelines.idea2video_pipeline import Idea2VideoPipeline

    video_pipeline = Idea2VideoPipeline(
        api_key=os.environ["AGNES_API_KEY"],
        video_duration=8,
        video_width=1280,
        video_height=720,
        working_dir=str(work / "vimax_cache"),
    )
    video_generator = video_pipeline.video_generator
    tts_pipelines = load_tts_pipelines()

    srt: list[str] = []
    elapsed = 0.0
    normalized: list[Path] = []
    fps = int(spec.get("fps", 24))

    for scene in spec["scenes"]:
        sid = safe_id(scene["id"])
        clip = clips / f"{sid}.mp4"
        wav = audio / f"{sid}.wav"
        scene_chars = scene.get("characters") or ([scene["speaker"]] if scene.get("speaker") else [])

        prompt = (
            "Characters: "
            + "; ".join(character_desc(spec["characters"][c]) for c in scene_chars if c in spec["characters"])
            + "\nAction: "
            + scene["action"]
            + "\nCamera: "
            + scene.get("camera", scene.get("camera_angle", "static cinematic shot"))
            + "\nVisual style: "
            + spec.get("style", "cinematic")
        )

        if not clip.exists():
            ref_paths: list[str] = []
            for character_id in scene_chars:
                ref = spec["characters"].get(character_id, {}).get("reference_image")
                if ref:
                    ref_path = Path(ref)
                    if not ref_path.is_absolute():
                        ref_path = ROOT / ref_path
                    if ref_path.exists():
                        ref_paths.append(str(ref_path.resolve()))

            req_dur = max(4, min(12, int(round(scene_target_duration(scene)))))
            for attempt in range(1, 4):
                try:
                    video = asyncio.run(
                        video_generator.generate_single_video(
                            prompt=prompt,
                            reference_image_paths=ref_paths,
                            duration=req_dur,
                            width=1280,
                            height=720,
                        )
                    )
                    video.save(str(clip))
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    delay = 15 * attempt
                    print(f"Agnes video attempt {attempt} failed; retrying in {delay}s.", flush=True)
                    time.sleep(delay)

        scene_audio_duration = make_scene_audio(tts_pipelines, scene, spec["characters"], wav, dialogue, srt, elapsed)
        duration = max(ffprobe_duration(clip), scene_audio_duration)
        normalized_clip = clips / f"{sid}_norm.mp4"
        run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(clip),
                "-i",
                str(wav),
                "-vf",
                f"scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps={fps}",
                "-af",
                "apad",
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(normalized_clip),
            ]
        )
        normalized.append(normalized_clip)
        elapsed += duration
        state["scenes"][sid] = {
            "clip": str(clip),
            "audio": str(wav),
            "normalized": str(normalized_clip),
            "duration": duration,
        }
        save_manifest(manifest_path, state)

    srt_path = work / "subtitles.srt"
    srt_path.write_text("\n".join(srt), encoding="utf-8")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    target_chunk = float(spec.get("target_chunk_seconds", 420))
    chunk_files: list[tuple[list[Path], float, float]] = []
    current: list[Path] = []
    current_duration = 0.0
    chunk_start = 0.0
    scene_durations = [state["scenes"][safe_id(x["id"])]["duration"] for x in spec["scenes"]]

    cue_data: list[tuple[float, float, str]] = []
    for block in srt:
        lines = block.strip().splitlines()
        if len(lines) >= 3 and " --> " in lines[1]:
            s_raw, e_raw = lines[1].split(" --> ", 1)
            cue_data.append((parse_srt_stamp(s_raw), parse_srt_stamp(e_raw), "\n".join(lines[2:])))

    for clip_path, duration in zip(normalized, scene_durations):
        if current and current_duration + duration > target_chunk:
            chunk_files.append((current, chunk_start, current_duration))
            chunk_start += current_duration
            current = []
            current_duration = 0.0
        current.append(clip_path)
        current_duration += duration
    if current:
        chunk_files.append((current, chunk_start, current_duration))

    final_chunks: list[Path] = []
    for ci, (items, begin, duration) in enumerate(chunk_files):
        list_path = work / f"chunk_{ci:03}.txt"
        list_path.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in items), encoding="utf-8")

        cues: list[str] = []
        for cue_start, cue_end, txt in cue_data:
            if begin <= cue_start < begin + duration:
                rel_s = cue_start - begin
                rel_e = max(rel_s + 0.1, min(cue_end, begin + duration) - begin)
                cues.append(f"{len(cues) + 1}\n{format_srt_stamp(rel_s)} --> {format_srt_stamp(rel_e)}\n{txt}\n")

        part_srt = work / f"chunk_{ci:03}.srt"
        part_srt.write_text("\n".join(cues) if cues else "1\n00:00:00,000 --> 00:00:00,500\n \n", encoding="utf-8")

        part = work / f"chunk_{ci:03}.mp4"
        escaped = part_srt.resolve().as_posix().replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-vf",
                f"subtitles='{escaped}'",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-t",
                f"{duration:.3f}",
                str(part),
            ]
        )
        final_chunks.append(part)

    final_list = work / "final_concat.txt"
    final_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in final_chunks), encoding="utf-8")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(final_list), "-c", "copy", "-t", "10800", str(output)])
    print(f"Created {output} ({min(elapsed, 10800) / 3600:.2f} hours)")


if __name__ == "__main__":
    main()

