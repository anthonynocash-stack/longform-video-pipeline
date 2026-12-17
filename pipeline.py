#!/usr/bin/env python3
"""Checkpointed script-to-video pipeline using ViMax-Agnes, Kokoro and FFmpeg."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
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


import textwrap


def _resolve_ref_image(char_id: str, char_cfg: dict) -> Path | None:
    ref = char_cfg.get("reference_image")
    if not ref:
        return None
    p = Path(ref)
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve() if p.exists() else None


def _wrap_lines(text: str, width: int, max_lines: int = 3) -> list[str]:
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return []
    lines = textwrap.wrap(cleaned, width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, width - 3)].rstrip() + "..."
    return lines


def _render_card_with_pil(
    scene: dict,
    characters: dict,
    out_png: Path,
    duration_sec: int,
) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:
        return False

    W, H = 1280, 720
    bg = Image.new("RGB", (W, H), (15, 23, 42))  # slate-900
    draw = ImageDraw.Draw(bg)

    def load_font(size: int, bold: bool = False):
        candidates = (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
            if bold
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
        for path in candidates:
            if Path(path).exists():
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    pass
        return ImageFont.load_default()

    font_badge = load_font(18, bold=True)
    font_title = load_font(30, bold=True)
    font_body = load_font(20, bold=False)
    font_small = load_font(16, bold=False)

    # Top accent bar & header card
    draw.rectangle([0, 0, W, 8], fill=(56, 189, 248))  # sky-400
    sid = str(scene.get("id", "scene"))
    chapter = str(scene.get("chapter", "Scene Slate"))
    draw.rounded_rectangle([48, 28, W - 48, 92], radius=12, fill=(30, 41, 59), outline=(51, 65, 85), width=1)
    draw.text((70, 48), f"{sid.upper()}  •  {chapter}  •  {duration_sec}s (LOCAL CARD)", fill=(125, 211, 252), font=font_badge)

    # Action & Camera panel (left/top)
    panel_bottom = 330
    draw.rounded_rectangle([48, 112, W - 48, panel_bottom], radius=14, fill=(24, 34, 52), outline=(51, 65, 85), width=1)
    draw.text((72, 130), "ACTION & DIRECTION", fill=(148, 163, 184), font=font_badge)

    y_cursor = 162
    for line in _wrap_lines(scene.get("action", ""), width=78, max_lines=3):
        draw.text((72, y_cursor), line, fill=(248, 250, 252), font=font_title if y_cursor == 162 else font_body)
        y_cursor += 36 if y_cursor == 162 else 28

    cam_text = scene.get("camera", scene.get("camera_angle", "Medium shot"))
    draw.text((72, panel_bottom - 44), f"Camera: {cam_text}", fill=(165, 243, 252), font=font_small)

    # Character Reference Cards row (bottom)
    scene_chars = scene.get("characters") or ([scene["speaker"]] if scene.get("speaker") else [])
    if not scene_chars:
        scene_chars = list(characters.keys())[:2]
    scene_chars = scene_chars[:3]  # up to 3 cards side-by-side cleanly

    draw.text((48, 352), "CHARACTER REFERENCE CARDS", fill=(148, 163, 184), font=font_badge)

    num_cards = max(1, len(scene_chars))
    gap = 20
    total_w = W - 96 - gap * (num_cards - 1)
    card_w = total_w // num_cards
    card_top = 384
    card_h = 286

    palette = [(56, 189, 248), (251, 146, 60), (52, 211, 153)]

    for idx, char_name in enumerate(scene_chars):
        cfg = characters.get(char_name, {})
        x0 = 48 + idx * (card_w + gap)
        x1 = x0 + card_w
        accent = palette[idx % len(palette)]

        draw.rounded_rectangle([x0, card_top, x1, card_top + card_h], radius=14, fill=(30, 41, 59), outline=accent, width=2)

        # Optional reference image thumbnail on left of card
        ref_path = _resolve_ref_image(char_name, cfg)
        text_x = x0 + 20
        if ref_path:
            try:
                thumb = Image.open(ref_path).convert("RGB")
                thumb_size = min(132, card_h - 40)
                thumb = ImageOps.fit(thumb, (thumb_size, thumb_size), method=Image.Resampling.LANCZOS)
                bg.paste(thumb, (x0 + 18, card_top + 20))
                text_x = x0 + 18 + thumb_size + 16
            except Exception:
                pass

        draw.text((text_x, card_top + 20), str(char_name).upper(), fill=accent, font=font_title)
        desc = cfg.get("description") or cfg.get("visual_lock") or "Consistent character appearance"
        wrap_w = max(18, (x1 - text_x - 18) // 11)
        cy = card_top + 62
        for dline in _wrap_lines(desc, width=wrap_w, max_lines=5):
            draw.text((text_x, cy), dline, fill=(226, 232, 240), font=font_small)
            cy += 24

    # Footer note
    draw.text((48, H - 34), "Local fallback card render • Re-run with --regen-fallbacks when Agnes Video is available", fill=(100, 116, 139), font=font_small)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    bg.save(str(out_png), format="PNG")
    return True


def generate_ffmpeg_fallback_clip(
    scene: dict,
    duration_sec: int,
    fps: int,
    out_clip: Path,
    reason: str,
    characters: dict | None = None,
) -> None:
    """Renders a clean character/scene reference card clip via Pillow + FFmpeg (or pure FFmpeg fallback)."""
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    dur = max(4, min(12, int(duration_sec)))
    sid = safe_id(str(scene.get("id", "scene")))
    card_png = out_clip.parent / f"{sid}_card.png"

    print(f"[Fallback Card] Rendering clean reference card for {sid} ({dur}s). Reason: {reason[:120]}", flush=True)
    used_pil = _render_card_with_pil(scene, characters or {}, card_png, dur)

    if used_pil and card_png.exists():
        # Subtle slow zoom-in over the reference card for gentle visual motion
        total_frames = max(1, dur * fps)
        vf = (
            f"scale=1408:792,"
            f"zoompan=z='min(zoom+0.0004,1.06)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s=1280x720:fps={fps},"
            f"format=yuv420p"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(card_png),
                "-vf",
                vf,
                "-t",
                f"{dur}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                str(out_clip),
            ]
        )
        return

    # Pure FFmpeg fallback if Pillow is unavailable
    label = re.sub(r"[^A-Za-z0-9 .,:-]", " ", f"{sid} | {scene.get('action', '')[:65]}")
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x0f172a:s=1280x720:r={fps}:d={dur}",
            "-vf",
            f"drawtext=text='{label}':fontcolor=white:fontsize=24:x=48:y=60:box=1:boxcolor=0x1e293b@0.85:boxborderw=10,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            str(out_clip),
        ]
    )

def load_tts_pipelines() -> dict[str, object]:
    try:
        import torch  # noqa: F401
        from kokoro import KPipeline
    except ImportError as e:
        raise RuntimeError("Install Kokoro and its documented runtime dependencies first.") from e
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
    run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
    )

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
    ap.add_argument(
        "--fallback-ffmpeg",
        action="store_true",
        help="Generate a local 720p FFmpeg clip and record fallback status in manifest.json when Agnes Video fails.",
    )
    ap.add_argument(
        "--max-video-attempts",
        type=int,
        default=1,
        help="Outer attempts per scene for Agnes Video (default: 1 since Agnes API already retries internally).",
    )
    ap.add_argument(
        "--regen-fallbacks",
        action="store_true",
        help="Re-attempt Agnes Video for scenes previously recorded with video_source='ffmpeg_fallback'.",
    )
    args = ap.parse_args()

    if not os.getenv("AGNES_API_KEY") and not args.fallback_ffmpeg:
        raise SystemExit("Set AGNES_API_KEY to a valid Agnes API key, or pass --fallback-ffmpeg.")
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
    state = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"scenes": {}, "summary": {}}
    )
    state.setdefault("scenes", {})

    repo = Path(args.vimax).resolve()
    if not (repo / "pipelines" / "idea2video_pipeline.py").exists():
        raise SystemExit(
            f"ViMax repository missing at {repo}; clone https://github.com/lcy362/vimax-agnes.git there."
        )

    sys.path.insert(0, str(repo))
    from pipelines.idea2video_pipeline import Idea2VideoPipeline

    video_generator = None
    if os.getenv("AGNES_API_KEY"):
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
    max_attempts = max(1, int(args.max_video_attempts))

    for scene in spec["scenes"]:
        sid = safe_id(scene["id"])
        clip = clips / f"{sid}.mp4"
        wav = audio / f"{sid}.wav"
        scene_chars = scene.get("characters") or ([scene["speaker"]] if scene.get("speaker") else [])
        prev_scene_state = state["scenes"].get(sid, {})
        prev_source = prev_scene_state.get("video_source", "unknown")

        req_dur = max(4, min(12, int(round(scene_target_duration(scene)))))
        should_regen_fallback = args.regen_fallbacks and prev_source == "ffmpeg_fallback"

        if not clip.exists() or should_regen_fallback:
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
            ref_paths: list[str] = []
            for character_id in scene_chars:
                ref = spec["characters"].get(character_id, {}).get("reference_image")
                if ref:
                    ref_path = Path(ref)
                    if not ref_path.is_absolute():
                        ref_path = ROOT / ref_path
                    if ref_path.exists():
                        ref_paths.append(str(ref_path.resolve()))

            video_source = "agnes_api"
            fallback_reason: str | None = None
            generated_via_agnes = False

            if video_generator is not None:
                for attempt in range(1, max_attempts + 1):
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
                        generated_via_agnes = True
                        break
                    except Exception as exc:
                        fallback_reason = f"{type(exc).__name__}: {exc}"
                        if attempt == max_attempts:
                            break
                        delay = 10 * attempt
                        print(f"Agnes video attempt {attempt} failed; retrying in {delay}s.", flush=True)
                        time.sleep(delay)
            else:
                fallback_reason = "AGNES_API_KEY not set"

            if not generated_via_agnes:
                if args.fallback_ffmpeg:
                    generate_ffmpeg_fallback_clip(
                        scene=scene,
                        duration_sec=req_dur,
                        fps=fps,
                        out_clip=clip,
                        reason=fallback_reason or "Agnes video generation failed",
                        characters=spec["characters"],
                    )
                    video_source = "ffmpeg_fallback"
                else:
                    raise RuntimeError(f"Agnes video failed for scene {sid}: {fallback_reason}")

            state["scenes"][sid] = {
                **prev_scene_state,
                "clip": str(clip),
                "video_source": video_source,
                "fallback": video_source == "ffmpeg_fallback",
                "fallback_reason": fallback_reason if video_source == "ffmpeg_fallback" else None,
            }
            save_manifest(manifest_path, state)
        else:
            video_source = prev_source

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
            "video_source": video_source,
            "fallback": video_source == "ffmpeg_fallback",
            "fallback_reason": state["scenes"].get(sid, {}).get("fallback_reason"),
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

    fallback_count = sum(1 for v in state["scenes"].values() if v.get("video_source") == "ffmpeg_fallback")
    state["summary"] = {
        "total_scenes": len(state["scenes"]),
        "fallback_clips": fallback_count,
        "agnes_clips": len(state["scenes"]) - fallback_count,
        "final_output": str(output),
    }
    save_manifest(manifest_path, state)
    print(f"Created {output} ({min(elapsed, 10800) / 3600:.2f} hours) | fallback_clips={fallback_count}")


if __name__ == "__main__":
    main()


