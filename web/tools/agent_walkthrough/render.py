"""Screenshot-faithful local walkthrough renderer for agent workflows.

The API accepts a JSON scene manifest and emits a 16:9 MP4, a VTT subtitle
track, a transcript, and a human-editable timeline. It reuses CoolCrypto's
bundled-FFmpeg and transition code from ``branddozer.presentation_video``;
voice mastering adapts the conservative EQ, de-essing, and compression chain
used by C4rr13rX's local course-audio renderer. No network TTS is called.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from branddozer.presentation_video import _blend, ffmpeg_exe

WIDTH, HEIGHT, FPS = 1920, 1080, 30
TRANSITION_SECONDS = 0.36
FRAME_DIR_NAME = "frames"


@dataclass(frozen=True)
class PreparedScene:
    source: dict[str, Any]
    image: Image.Image
    duration: float
    audio: Path | None
    audio_duration: float
    cues: tuple[tuple[float, float, str], ...]


def _font(size: int, bold: bool = False):
    candidates = ([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
                  if bold else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"])
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _audio_duration(path: Path) -> float:
    if path.suffix.lower() != ".wav":
        raise ValueError(f"Use local WAV narration assets (received {path.name}).")
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() not in (1, 2) or stream.getframerate() < 8000:
            raise ValueError(f"Unsupported narration WAV format: {path}")
        return stream.getnframes() / stream.getframerate()


def _words(text: str) -> list[str]:
    return re.findall(r"[^\s]+", text.strip())


def _weight(word: str) -> float:
    letters = re.sub(r"[^A-Za-z0-9]", "", word).lower()
    syllables = max(1, len(re.findall(r"[aeiouy]+", letters)))
    return syllables * 1.6 + min(len(letters), 12) * 0.05


def _caption_cues(text: str, duration: float, audio_path: Path | None = None,
                  max_words: int = 9):
    words = _words(text)
    if not words or duration <= 0:
        return ()
    groups = [words[i:i + max_words] for i in range(0, len(words), max_words)]
    word_times = _estimate_word_times(words, duration, audio_path)
    result = []
    for offset, group in enumerate(groups):
        first, last = offset * max_words, min(len(words) - 1, (offset + 1) * max_words - 1)
        start, end = word_times[first][0], word_times[last][1]
        result.append((start, max(start + 0.05, end), " ".join(group)))
    if result and not audio_path:
        result[-1] = (result[-1][0], duration, result[-1][2])
    return tuple(result)


def _estimate_word_times(words: list[str], duration: float,
                         audio_path: Path | None) -> list[tuple[float, float]]:
    """Estimate words against voiced WAV frames, adapted from C4's local DSP."""
    voiced: list[int] = []
    energy: np.ndarray | None = None
    frame_seconds = 0.01
    if audio_path:
        try:
            with wave.open(str(audio_path), "rb") as stream:
                channels, rate, width = stream.getnchannels(), stream.getframerate(), stream.getsampwidth()
                raw = stream.readframes(stream.getnframes())
            if width == 2 and channels in (1, 2):
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if channels == 2:
                    pcm = pcm.reshape(-1, 2).mean(axis=1)
                frame_size = max(1, round(rate * frame_seconds))
                energies = [float(np.sqrt(np.mean(np.square(pcm[i:i + frame_size]))))
                            for i in range(0, len(pcm), frame_size)]
                energy = np.asarray(energies, dtype=np.float32)
                if len(energy):
                    threshold = max(0.002, float(np.percentile(energy, 90)) * 0.085)
                    active = energy >= threshold
                    # Bridge a one-frame consonant gap, retaining real pauses.
                    if len(active) > 2:
                        active[1:-1] |= active[:-2] & active[2:]
                    voiced = np.flatnonzero(active).tolist()
        except (OSError, ValueError, EOFError):
            voiced = []

    weights = [_weight(word) for word in words]
    total = sum(weights) or 1.0
    if not voiced:
        passed, result = 0.0, []
        for weight in weights:
            start = duration * passed / total
            passed += weight
            result.append((start, duration * passed / total))
        return result

    cumulative = [0.0]
    for weight in weights:
        cumulative.append(cumulative[-1] + weight)

    def snap(position: float) -> float:
        slot = max(0, min(len(voiced) - 1, round(position * (len(voiced) - 1))))
        frame = voiced[slot]
        if energy is not None:
            left, right = max(0, frame - 5), min(len(energy) - 1, frame + 5)
            frame = min(range(left, right + 1), key=lambda candidate: float(energy[candidate]))
        return max(0.0, min(duration, frame * frame_seconds))

    bounds = [min(duration, voiced[0] * frame_seconds)]
    for weight_sum in cumulative[1:-1]:
        bounds.append(snap(weight_sum / total))
    bounds.append(min(duration, (voiced[-1] + 1) * frame_seconds))
    voiced_end = bounds[-1]
    for i in range(1, len(bounds) - 1):
        earliest = bounds[i - 1] + 0.015
        latest = voiced_end - 0.015 * (len(bounds) - 1 - i)
        bounds[i] = min(max(bounds[i], earliest), latest)
    return [(bounds[i], max(bounds[i], bounds[i + 1])) for i in range(len(words))]


def _draw_wrapped(draw: ImageDraw.ImageDraw, text: str, font, width: int):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def _render_scene(scene: dict[str, Any], image_path: Path, index: int, total: int,
                  cue_text: str = "") -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (235, 239, 244))
    draw = ImageDraw.Draw(canvas)
    accent = scene.get("accent", "#31527d")
    draw.rectangle((0, 0, WIDTH, 72), fill=(8, 25, 45))
    draw.text((78, 21), str(scene.get("product", "Jira app walkthrough")),
              font=_font(25, True), fill=(246, 249, 252))
    draw.text((WIDTH - 78, 26), f"{index:02d} / {total:02d}", anchor="ra",
              font=_font(20, True), fill=accent)

    kind = scene.get("kind", "screenshot")
    if kind in {"brand", "product"}:
        content = Image.open(image_path).convert("RGBA")
        max_width, max_height = (1420, 610) if kind == "brand" else (250, 250)
        content.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        x, y = (WIDTH - content.width) // 2, 190 if kind == "brand" else 160
        canvas.paste(content, (x, y), content if content.mode == "RGBA" else None)
        title = scene.get("title", "")
        draw.text((WIDTH // 2, 750 if kind == "brand" else 525), title,
                  anchor="mm", font=_font(43, True), fill=(17, 37, 62))
        if kind == "product":
            draw.text((WIDTH // 2, 590), "DESKTOP WALKTHROUGH", anchor="mm",
                      font=_font(22, True), fill=(82, 101, 121))
        return canvas

    screenshot = Image.open(image_path).convert("RGB")
    screenshot.thumbnail((1744, 746), Image.Resampling.LANCZOS)
    x = (WIDTH - screenshot.width) // 2
    y = 90 + (754 - screenshot.height) // 2
    draw.rounded_rectangle((x - 5, y - 5, x + screenshot.width + 5, y + screenshot.height + 5),
                           radius=9, fill=(255, 255, 255), outline=(202, 211, 220), width=2)
    canvas.paste(screenshot, (x, y))

    target = scene.get("target")
    if isinstance(target, list) and len(target) == 2:
        with Image.open(image_path) as src:
            scale = min(1744 / src.width, 746 / src.height)
        px, py = x + round(target[0] * scale), y + round(target[1] * scale)
        draw.ellipse((px - 24, py - 24, px + 24, py + 24), outline=accent, width=6)
        points = [(px, py), (px + 5, py + 35), (px + 14, py + 26),
                  (px + 26, py + 44), (px + 34, py + 38), (px + 21, py + 20),
                  (px + 37, py + 18)]
        draw.polygon(points, fill=(255, 255, 255), outline=(16, 32, 51))
        draw.line(points + [points[0]], fill=(16, 32, 51), width=3)

    draw.rectangle((0, 865, WIDTH, HEIGHT), fill=(8, 25, 45))
    title_font, body_font = _font(30, True), _font(22)
    draw.text((78, 888), str(scene.get("title", "")), font=title_font, fill=(248, 250, 252))
    description = cue_text or str(scene.get("narration_text", ""))
    lines = _draw_wrapped(draw, description, body_font, WIDTH - 156)
    for line_no, line in enumerate(lines[:3]):
        draw.text((80, 935 + line_no * 30), line, font=body_font, fill=(200, 214, 229))
    return canvas


def _master_audio(source: Path, target: Path) -> None:
    """Apply C4's time-preserving voice EQ/de-esser/compressor style locally."""
    filters = (
        "equalizer=f=135:t=q:w=1.2:g=2.0,"
        "equalizer=f=510:t=q:w=2.2:g=1.3,"
        "equalizer=f=1520:t=q:w=2.4:g=1.2,"
        "highshelf=f=6200:g=-1.8,"
        "acompressor=threshold=0.89:ratio=2.0:attack=12:release=90:makeup=1.15,"
        "alimiter=limit=0.90"
    )
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(source),
                    "-af", filters, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(target)],
                   check=True)


def validate_manifest(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Manifest must include a non-empty scenes array.")
    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict) or not scene.get("image"):
            raise ValueError(f"Scene {index} must name an image file.")
        image = _resolve(path.parent, scene["image"])
        if not image.is_file():
            raise FileNotFoundError(f"Scene {index} screenshot/image is missing: {image}")
        audio = scene.get("audio") or scene.get("narration")
        if audio:
            audio_path = _resolve(path.parent, audio)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Scene {index} narration is missing: {audio_path}")
            _audio_duration(audio_path)
            if not str(scene.get("narration_text") or scene.get("narrationText") or "").strip():
                raise ValueError(f"Scene {index} has audio but no narration text for captions.")
    return manifest


def render_walkthrough(manifest_path: str | Path, output_path: str | Path,
                       *, fps: int = FPS, transition: str = "crossfade",
                       master_voice: bool = True, keep_frames: bool = True) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    manifest = validate_manifest(manifest_file)
    base, output = manifest_file.parent, Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = output.parent / FRAME_DIR_NAME
    frame_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[PreparedScene] = []
    for source_raw in manifest["scenes"]:
        source = dict(source_raw)
        source.setdefault("product", manifest.get("product", "Jira app walkthrough"))
        image_path = _resolve(base, source["image"])
        raw_audio = source.get("audio") or source.get("narration")
        audio = _resolve(base, raw_audio) if raw_audio else None
        audio_duration = _audio_duration(audio) if audio else 0.0
        duration = float(source.get("seconds") or source.get("duration_seconds") or (audio_duration + 0.8 if audio else 3.0))
        if audio and duration < audio_duration:
            duration = audio_duration
        text = str(source.get("narration_text") or source.get("narrationText") or "")
        prepared.append(PreparedScene(source, Image.open(image_path).convert("RGB"),
                                      duration, audio, audio_duration,
                                      _caption_cues(text, audio_duration, audio)))

    prepared_audio: list[Path | None] = []
    temp_root = Path(tempfile.mkdtemp(prefix="agent-walkthrough-"))
    try:
        for index, item in enumerate(prepared):
            if item.audio and master_voice:
                mastered = temp_root / f"voice-{index:03d}.wav"
                _master_audio(item.audio, mastered)
                prepared_audio.append(mastered)
            else:
                prepared_audio.append(item.audio)

        temp_video = temp_root / "video-only.mp4"
        encoder = ffmpeg_exe()
        process = subprocess.Popen([
            encoder, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp_video),
        ], stdin=subprocess.PIPE)
        if process.stdin is None:
            raise RuntimeError("Could not open ffmpeg video stream.")

        timeline: list[dict[str, Any]] = []
        cursor = 0.0
        previous_frame = None
        for index, item in enumerate(prepared):
            cue_index = 0
            source = item.source
            cue_frames = []
            cue_labels = [cue[2] for cue in item.cues] or [""]
            cue_labels.append("")
            for cue_label in cue_labels:
                cue_frame = _render_scene(source, _resolve(base, source["image"]),
                                          index + 1, len(prepared), cue_label)
                cue_frames.append(np.asarray(cue_frame, dtype=np.uint8))
            # Keep a still per scene alongside the MP4 for an editable storyboard.
            Image.fromarray(cue_frames[0]).save(frame_dir / f"scene-{index + 1:02d}.png")
            frame = cue_frames[0]
            start = cursor
            frames = max(1, round(item.duration * fps))
            for frame_no in range(frames):
                elapsed = frame_no / fps
                while cue_index + 1 < len(item.cues) and elapsed >= item.cues[cue_index][1]:
                    cue_index += 1
                if item.cues:
                    frame = cue_frames[cue_index] if elapsed < item.audio_duration else cue_frames[-1]
                process.stdin.write(frame.tobytes())
            cursor += frames / fps
            timeline.append({"index": index + 1, "title": source.get("title", ""),
                              "start": start, "duration": frames / fps,
                              "audio_duration": item.audio_duration,
                              "image": str(_resolve(base, source["image"]))})
            previous_frame = frame
            if index < len(prepared) - 1 and transition != "cut":
                next_item = prepared[index + 1]
                next_scene = _render_scene(next_item.source,
                                           _resolve(base, next_item.source["image"]),
                                           index + 2, len(prepared),
                                           next_item.cues[0][2] if next_item.cues else "")
                next_frame = np.asarray(next_scene, dtype=np.uint8)
                steps = max(1, round(TRANSITION_SECONDS * fps))
                for step in range(steps):
                    process.stdin.write(_blend(previous_frame, next_frame,
                                               (step + 1) / steps, transition).tobytes())
                cursor += steps / fps
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed while rendering the screenshot timeline.")

        pcm_parts = []
        cursor = 0.0
        captions = ["WEBVTT", ""]
        transcript = [manifest.get("product", "Jira app walkthrough"), ""]
        for index, item in enumerate(prepared):
            transcript.extend([str(item.source.get("title", "")),
                               str(item.source.get("narration_text") or item.source.get("narrationText") or ""), ""])
            audio = prepared_audio[index]
            if audio:
                normalized = temp_root / f"voice-48k-{index:03d}.wav"
                subprocess.run([encoder, "-y", "-v", "error", "-i", str(audio), "-ac", "2",
                                "-ar", "48000", "-c:a", "pcm_s16le", str(normalized)], check=True)
                with wave.open(str(normalized), "rb") as stream:
                    samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").copy()
                pcm_parts.append(samples)
                for begin, end, words in item.cues:
                    captions.extend([f"{_timestamp(cursor + begin)} --> {_timestamp(cursor + end)}", words, ""])
            else:
                pcm_parts.append(np.zeros(round(item.duration * 48000) * 2, dtype="<i2"))
            actual_duration = len(pcm_parts[-1]) / (48000 * 2)
            if actual_duration < item.duration:
                pcm_parts.append(np.zeros(round((item.duration - actual_duration) * 48000) * 2,
                                          dtype="<i2"))
            cursor += item.duration
            if index < len(prepared) - 1 and transition != "cut":
                pad = round(TRANSITION_SECONDS * 48000) * 2
                pcm_parts.append(np.zeros(pad, dtype="<i2"))
                cursor += pad / (48000 * 2)

        mixed = temp_root / "narration.wav"
        with wave.open(str(mixed), "wb") as stream:
            stream.setnchannels(2)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(np.concatenate(pcm_parts).astype("<i2", copy=False).tobytes())

        subprocess.run([encoder, "-y", "-v", "error", "-i", str(temp_video), "-i", str(mixed),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "160k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
                        str(output)], check=True)

        vtt = output.with_suffix(".vtt")
        vtt.write_text("\n".join(captions), encoding="utf-8")
        output.with_suffix(".txt").write_text("\n".join(transcript), encoding="utf-8")
        output.with_suffix(".timeline.json").write_text(json.dumps({
            "product": manifest.get("product"), "resolution": f"{WIDTH}x{HEIGHT}",
            "fps": fps, "transition": transition, "voice_master": "C4-inspired local EQ/de-esser/compression" if master_voice else "none",
            "scenes": timeline, "duration_seconds": round(cursor, 3),
            "publication_state": "local review draft only",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if not keep_frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
        return {"path": str(output), "bytes": output.stat().st_size,
                "duration_seconds": round(cursor, 3), "scenes": len(prepared),
                "captions": str(vtt), "timeline": str(output.with_suffix(".timeline.json"))}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _timestamp(seconds: float) -> str:
    milliseconds = round(max(0, seconds) * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Render exact-screen Jira app walkthroughs locally.")
    parser.add_argument("manifest", type=Path, help="Scene manifest JSON")
    parser.add_argument("--output", type=Path, help="Output MP4 path")
    parser.add_argument("--validate", action="store_true", help="Validate manifest assets only")
    parser.add_argument("--transition", choices=("crossfade", "fade", "slide_left", "cut"), default="crossfade")
    parser.add_argument("--no-master-voice", action="store_true")
    args = parser.parse_args()
    manifest = validate_manifest(args.manifest)
    if args.validate:
        print(json.dumps({"valid": True, "product": manifest.get("product"),
                          "scenes": len(manifest["scenes"])}, indent=2))
        return 0
    output = args.output or args.manifest.with_name(f"{manifest.get('app', 'walkthrough')}-walkthrough.mp4")
    result = render_walkthrough(args.manifest, output, transition=args.transition,
                                master_voice=not args.no_master_voice)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
