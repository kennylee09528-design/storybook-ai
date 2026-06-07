from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from config import Settings


class VideoComposer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def compose(
        self,
        images: list[str | Path],
        audios: list[str | Path],
        texts: list[str] | Path | str | None = None,
        title: str | None = None,
        output_path: str | Path | None = None,
        bgm_path: str | Path | None = None,
    ) -> str:
        images = [Path(path) for path in images]
        audios = [Path(path) for path in audios]

        if isinstance(texts, (str, Path)) and output_path is None and title is None:
            return str(self._compose_legacy(images, audios, Path(texts)))

        if texts is None or title is None or output_path is None:
            raise ValueError("texts, title, and output_path are required")
        if len(images) != len(audios) or len(images) != len(texts):
            raise ValueError("images, audios, and texts must have the same length")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_dir = Path(tempfile.mkdtemp(prefix="video_segments_", dir=str(output_path.parent)))
        try:
            segments: list[Path] = []
            cover_path = temp_dir / "segment_000.mp4"
            self._create_cover_segment(images[0], title, cover_path)
            segments.append(cover_path)

            for index, (image, audio, text) in enumerate(zip(images, audios, texts), start=1):
                duration = self._probe_duration(audio) + 1.5
                segment_path = temp_dir / f"segment_{index:03d}.mp4"
                self._create_page_segment(image, audio, text, duration, segment_path)
                segments.append(segment_path)

            concat_path = temp_dir / "concat.txt"
            self._write_concat_file(segments, concat_path)
            joined_path = temp_dir / "joined.mp4"
            self._concat_segments(concat_path, joined_path)

            if bgm_path:
                self._mix_bgm(joined_path, Path(bgm_path), output_path)
            else:
                shutil.move(str(joined_path), output_path)

            return str(output_path)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _compose_legacy(self, images: list[Path], audios: list[Path], output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        texts = ["" for _ in images]
        output_path = output_dir / "storybook.mp4"
        self.compose(images, audios, texts, "AI 有声绘本", output_path)
        return output_path

    def _create_cover_segment(self, image: Path, title: str, output_path: Path) -> None:
        filters = [
            self._scale_pad_filter(),
            self._drawtext_filter(
                text=title,
                font_size=78,
                x="(w-text_w)/2",
                y="(h-text_h)/2",
                box=True,
            ),
            "format=yuv420p",
        ]
        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-t",
            "4",
            "-i",
            str(image),
            "-f",
            "lavfi",
            "-t",
            "4",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-vf",
            ",".join(filters),
            "-r",
            str(self.settings.video_fps),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
        self._run(cmd)

    def _create_page_segment(self, image: Path, audio: Path, text: str, duration: float, output_path: Path) -> None:
        filters = [
            self._scale_pad_filter(),
            self._drawtext_filter(
                text=text,
                font_size=46,
                x="(w-text_w)/2",
                y="h-text_h-72",
                box=True,
            ),
            "format=yuv420p",
        ]
        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(image),
            "-i",
            str(audio),
            "-vf",
            ",".join(filters),
            "-r",
            str(self.settings.video_fps),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{duration:.3f}",
            "-shortest",
            str(output_path),
        ]
        self._run(cmd)

    def _concat_segments(self, concat_path: Path, output_path: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(self.settings.video_fps),
            str(output_path),
        ]
        self._run(cmd)

    def _mix_bgm(self, video_path: Path, bgm_path: Path, output_path: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-stream_loop",
            "-1",
            "-i",
            str(bgm_path),
            "-filter_complex",
            "[1:a]volume=0.12[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map",
            "0:v:0",
            "-map",
            "[a]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
        self._run(cmd)

    def _probe_duration(self, audio_path: Path) -> float:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(audio_path),
        ]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        data: dict[str, Any] = json.loads(result.stdout)
        return float(data["format"]["duration"])

    def _write_concat_file(self, segments: list[Path], concat_path: Path) -> None:
        with concat_path.open("w", encoding="utf-8") as fp:
            for segment in segments:
                fp.write(f"file '{segment.resolve()}'\n")

    def _scale_pad_filter(self) -> str:
        width = self.settings.video_width
        height = self.settings.video_height
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:white"
        )

    def _drawtext_filter(self, text: str, font_size: int, x: str, y: str, box: bool = False) -> str:
        font_path = self._escape_drawtext(str(self.settings.font_path))
        escaped_text = self._escape_drawtext(text)
        box_options = ":box=1:boxcolor=white@0.72:boxborderw=28" if box else ""
        return (
            f"drawtext=fontfile='{font_path}':text='{escaped_text}':"
            f"fontsize={font_size}:fontcolor=#202020:x={x}:y={y}:"
            f"line_spacing=14{box_options}"
        )

    def _escape_drawtext(self, value: str) -> str:
        return (
            value.replace("\\", "\\\\")
            .replace(":", "\\:")
            .replace("'", "\\'")
            .replace("%", "\\%")
            .replace("\n", "\\n")
        )

    def _run(self, cmd: list[str]) -> None:
        subprocess.run(cmd, check=True)

