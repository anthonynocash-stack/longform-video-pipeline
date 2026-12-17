#!/usr/bin/env python3
"""Checkpointed script-to-video pipeline using ViMax-Agnes, Kokoro and FFmpeg.

Each JSON scene is sent to ViMax as a one-scene creative, so video generation
remains short-shot based. Speech is synthesized per dialogue line and placed
sequentially over that scene. Requires a usable Agnes API key and FFmpeg.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)

def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "format=duration","-of","default=noprint_wrappers=1:nokey=1",str(path)],text=True)
    return float(out.strip())

def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value)

def save_manifest(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)

def load_tts():
    try:
        import torch
        from kokoro import KPipeline
    except ImportError as e:
        raise RuntimeError("Install Kokoro and its documented runtime dependencies first.") from e
    # Kokoro's English pipeline supports preset voices such as af_bella/am_michael.
    return KPipeline(lang_code="a")

def synthesize(pipeline, text: str, voice: str, output: Path) -> None:
    import soundfile as sf
    import numpy as np
    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=1.0):
        if audio is not None:
            chunks.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
    if not chunks:
        raise RuntimeError(f"Kokoro returned no audio for: {text[:60]}")
    sf.write(str(output), np.concatenate(chunks), 24000)

def make_scene_audio(tts, scene: dict, characters: dict, target: Path,
                     dialogue_dir: Path, srt_lines: list[str], start_time: float) -> float:
    lines = scene.get("dialogue", [])
    rendered, elapsed = [], 0.0
    for index, line in enumerate(lines):
        speaker = line["speaker"]
        if speaker not in characters:
            raise ValueError(f"Unknown speaker {speaker!r}")
        wav = dialogue_dir / f"{safe_id(scene['id'])}_{index:03}.wav"
        if not wav.exists():
            synthesize(tts, line["text"], characters[speaker]["kokoro_voice"], wav)
        duration = ffprobe_duration(wav)
        rendered.append((wav, elapsed, duration, speaker, line["text"]))
        elapsed += duration + 0.25
    if elapsed == 0:
        run(["ffmpeg","-y","-f","lavfi","-i","anullsrc=r=24000:cl=stereo",
             "-t",str(scene["duration_seconds"]),"-c:a","pcm_s16le",str(target)])
        return float(scene["duration_seconds"])
    inputs=[]
    for wav, _, _, _, _ in rendered:
        inputs += ["-i",str(wav)]
    filters=[]
    for i, (_, delay, _, _, _) in enumerate(rendered):
        filters.append(f"[{i}:a]adelay={int(delay*1000)}|{int(delay*1000)},aformat=sample_rates=24000:channel_layouts=stereo[a{i}]")
    labels="".join(f"[a{i}]" for i in range(len(rendered)))
    filters.append(f"{labels}amix=inputs={len(rendered)}:duration=longest:normalize=0[out]")
    run(["ffmpeg","-y",*inputs,"-filter_complex",";".join(filters),"-map","[out]",
         "-c:a","pcm_s16le",str(target)])
    for _, delay, dur, speaker, text in rendered:
        begin=start_time+delay; end=begin+dur
        def stamp(s):
            ms=int(s*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); sec,ms=divmod(ms,1000)
            return f"{h:02}:{m:02}:{sec:02},{ms:03}"
        srt_lines.append(f"{len(srt_lines)+1}\n{stamp(begin)} --> {stamp(end)}\n{speaker}: {text}\n")
    return max(float(scene["duration_seconds"]), elapsed)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--script",default="script.json")
    ap.add_argument("--work",default="work")
    ap.add_argument("--output",default="output/final.mp4")
    ap.add_argument("--vimax",default="vendor/vimax-agnes")
    args=ap.parse_args()
    if not os.getenv("AGNES_API_KEY"):
        raise SystemExit("Set AGNES_API_KEY to a valid Agnes API key.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("Install FFmpeg and ensure ffmpeg/ffprobe are on PATH.")
    spec=json.loads(Path(args.script).read_text(encoding="utf-8"))
    work=Path(args.work); clips=work/"clips"; audio=work/"audio"; dialogue=work/"dialogue"
    for d in (clips,audio,dialogue): d.mkdir(parents=True,exist_ok=True)
    manifest_path=work/"manifest.json"
    state=json.loads(manifest_path.read_text()) if manifest_path.exists() else {"scenes":{}}
    repo=Path(args.vimax).resolve()
    if not (repo/"pipelines"/"idea2video_pipeline.py").exists():
        raise SystemExit(f"ViMax repository missing at {repo}; clone https://github.com/lcy362/vimax-agnes.git there.")
    # Call ViMax's video backend directly; skip its story writer and image
    # generator so only the authored scene prompt reaches Agnes chat/video.
    sys.path.insert(0,str(repo))
    from pipelines.idea2video_pipeline import Idea2VideoPipeline
    video_pipeline=Idea2VideoPipeline(
        api_key=os.environ["AGNES_API_KEY"],video_duration=8,
        video_width=1280,video_height=720,
        working_dir=str(work/"vimax_cache")
    )
    video_generator=video_pipeline.video_generator
    tts=load_tts()
    srt=[]; elapsed=0.0; normalized=[]
    for scene in spec["scenes"]:
        sid=safe_id(scene["id"]); clip=clips/f"{sid}.mp4"; wav=audio/f"{sid}.wav"
        prompt=("Characters: " + "; ".join(spec["characters"][c]["description"] for c in scene.get("characters",[]))
          + "\nAction: " + scene["action"] + "\nCamera: " + scene.get("camera","static cinematic shot")
          + "\nVisual style: " + spec.get("style","cinematic"))
        if not clip.exists():
            ref_paths=[]
            for character_id in scene.get("characters",[]):
                ref=spec["characters"][character_id].get("reference_image")
                if ref:
                    ref_path=Path(ref)
                    if not ref_path.is_absolute(): ref_path=ROOT/ref_path
                    if ref_path.exists(): ref_paths.append(str(ref_path.resolve()))
            import asyncio
            for attempt in range(1,4):
                try:
                    video=asyncio.run(video_generator.generate_single_video(
                        prompt=prompt,reference_image_paths=ref_paths,
                        duration=max(4,min(12,int(scene["duration_seconds"]))),
                        width=1280,height=720
                    ))
                    video.save(str(clip))
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    delay=15*attempt
                    print(f"Agnes video attempt {attempt} failed; retrying in {delay}s.",flush=True)
                    time.sleep(delay)
        scene_audio_duration=make_scene_audio(
            tts,scene,spec["characters"],wav,dialogue,srt,elapsed
        )
        duration=max(ffprobe_duration(clip),scene_audio_duration)
        # Normalize each scene to common H.264/AAC inputs for concat demuxer.
        normalized_clip=clips/f"{sid}_norm.mp4"
        run(["ffmpeg","-y","-stream_loop","-1","-i",str(clip),"-i",str(wav),"-vf",
          f"scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps={spec.get('fps',24)}",
          "-af","apad","-t",str(duration),"-c:v","libx264","-preset","ultrafast","-pix_fmt","yuv420p",
          "-c:a","aac","-ar","48000","-ac","2",str(normalized_clip)])
        normalized.append(normalized_clip); elapsed += duration
        state["scenes"][sid]={"clip":str(clip),"audio":str(wav),"normalized":str(normalized_clip),"duration":duration}
        save_manifest(manifest_path,state)
    srt_path=work/"subtitles.srt"; srt_path.write_text("\n".join(srt),encoding="utf-8")
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    # Burn subtitles in bounded ~7 minute parts, then stream-copy the parts.
    target_chunk=float(spec.get("target_chunk_seconds",420))
    chunk_files=[]; current=[]; current_duration=0.0; chunk_start=0.0
    scene_durations=[state["scenes"][safe_id(x["id"])]["duration"] for x in spec["scenes"]]
    all_cues=[]
    for block in srt:
        lines=block.strip().splitlines()
        if len(lines)>=3:
            all_cues.append((lines[1],"\n".join(lines[2:])))
    def parse_stamp(value):
        hh,mm,rest=value.split(":"); ss,ms=rest.split(",")
        return int(hh)*3600+int(mm)*60+int(ss)+int(ms)/1000
    cue_data=[(parse_stamp(x.split(" --> ")[0]),parse_stamp(x.split(" --> ")[1]),txt)
              for x,txt in all_cues]
    elapsed_before=0.0
    for index,(clip_path,duration) in enumerate(zip(normalized,scene_durations)):
        if current and current_duration+duration>target_chunk:
            chunk_files.append((current,chunk_start,current_duration))
            chunk_start+=current_duration; current=[]; current_duration=0.0
        current.append(clip_path); current_duration+=duration
    if current: chunk_files.append((current,chunk_start,current_duration))
    final_chunks=[]
    for ci,(items,begin,duration) in enumerate(chunk_files):
        list_path=work/f"chunk_{ci:03}.txt"
        list_path.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in items),encoding="utf-8")
        cues=[]
        for cue_start,cue_end,txt in cue_data:
            if begin <= cue_start < begin+duration:
                def stamp(seconds):
                    ms=int(max(0,seconds)*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); sec,ms=divmod(ms,1000)
                    return f"{h:02}:{m:02}:{sec:02},{ms:03}"
                cues.append(f"{len(cues)+1}\n{stamp(cue_start-begin)} --> {stamp(min(cue_end,begin+duration)-begin)}\n{txt}\n")
        part_srt=work/f"chunk_{ci:03}.srt"; part_srt.write_text("\n".join(cues),encoding="utf-8")
        part=work/f"chunk_{ci:03}.mp4"
        escaped=part_srt.resolve().as_posix().replace(":","\\:").replace("'","\\'")
        run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(list_path),
             "-vf",f"subtitles='{escaped}'","-c:v","libx264","-preset","ultrafast",
             "-crf","23","-c:a","aac","-b:a","160k","-t",str(duration),str(part)])
        final_chunks.append(part)
    final_list=work/"final_concat.txt"
    final_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in final_chunks),encoding="utf-8")
    run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(final_list),
         "-c","copy","-t","10800",str(output)])
    print(f"Created {output} ({min(elapsed,10800)/3600:.2f} hours)")

if __name__=="__main__": main()
