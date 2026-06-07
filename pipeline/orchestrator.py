from __future__ import annotations

import gc
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from config import Settings, settings
from pipeline.image_generator import ImageGenerator
from pipeline.pdf_composer import PDFComposer
from pipeline.story_generator import StoryGenerator, StoryResult
from pipeline.video_composer import VideoComposer
from pipeline.voice_cloner import VoiceCloner


class StorybookOrchestrator:
    def __init__(self, settings: Settings = settings) -> None:
        self.settings = settings
        self.story_generator = StoryGenerator(settings)
        self.video_composer = VideoComposer(settings)
        self.pdf_comp = PDFComposer(settings)

    async def generate(
        self,
        voice_path: str | Path,
        theme: str,
        style: str = "watercolor",
        bgm_path: str | Path | None = None,
    ) -> dict[str, Any]:
        self.settings.ensure_dirs()
        self._reset_gpu_peak()

        run_dir = self._new_run_dir()
        run_dir.mkdir(parents=True, exist_ok=True)
        progress_path = run_dir / "progress.json"
        progress: dict[str, Any] = {
            "status": "running",
            "theme": theme,
            "style": style,
            "run_dir": str(run_dir),
            "steps": {},
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._write_progress(progress_path, progress)

        uploaded_audio = run_dir / Path(voice_path).name
        shutil.copy2(voice_path, uploaded_audio)
        progress["reference_voice"] = str(uploaded_audio)
        self._write_progress(progress_path, progress)

        try:
            story = await self._generate_story(theme, style, run_dir, progress, progress_path)
            image_paths = self._generate_images(story, style, run_dir, progress, progress_path)
            audio_paths = self._generate_audio(story, uploaded_audio, run_dir, progress, progress_path)
            video_path = self._compose_video(story, image_paths, audio_paths, run_dir, progress, progress_path, bgm_path)
            pdf_path = self._compose_pdf(story, image_paths, run_dir, progress, progress_path)

            progress["status"] = "completed"
            progress["outputs"] = {
                "story": str(run_dir / "story.json"),
                "images": [str(path) for path in image_paths],
                "audios": [str(path) for path in audio_paths],
                "video": str(video_path),
                "pdf": str(pdf_path),
            }
            progress["gpu_peak_mb"] = self._gpu_peak_mb()
            progress["completed_at"] = datetime.now().isoformat(timespec="seconds")
            self._write_progress(progress_path, progress)

            return {
                "run_dir": str(run_dir),
                "progress": str(progress_path),
                "story": str(run_dir / "story.json"),
                "images": [str(path) for path in image_paths],
                "audios": [str(path) for path in audio_paths],
                "video": str(video_path),
                "pdf": str(pdf_path),
                "gpu_peak_mb": progress["gpu_peak_mb"],
                "steps": progress["steps"],
            }
        except Exception as exc:
            self._mark_running_steps_failed(progress, exc)
            progress["status"] = "failed"
            progress["error"] = f"{type(exc).__name__}: {exc}"
            progress["gpu_peak_mb"] = self._gpu_peak_mb()
            progress["failed_at"] = datetime.now().isoformat(timespec="seconds")
            self._write_progress(progress_path, progress)
            raise
        finally:
            self._clear_gpu_memory()

    async def run(self, theme: str, reference_audio: Path) -> dict[str, Any]:
        return await self.generate(voice_path=reference_audio, theme=theme)

    async def _generate_story(
        self,
        theme: str,
        style: str,
        run_dir: Path,
        progress: dict[str, Any],
        progress_path: Path,
    ) -> StoryResult:
        step = "story"
        start = self._start_step(progress, progress_path, step)
        story = await self.story_generator.generate(theme=theme, style=style)

        story_path = run_dir / "story.json"
        story_path.write_text(
            json.dumps(
                {
                    "title": story.title,
                    "character_description_en": story.character_description_en,
                    "pages": [page.__dict__ for page in story.pages],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._finish_step(progress, progress_path, step, start, {"story": str(story_path), "pages": len(story.pages)})
        return story

    def _generate_images(
        self,
        story: StoryResult,
        style: str,
        run_dir: Path,
        progress: dict[str, Any],
        progress_path: Path,
    ) -> list[Path]:
        step = "images"
        start = self._start_step(progress, progress_path, step)
        image_generator = ImageGenerator(self.settings)
        try:
            image_generator.load()
            paths = image_generator.generate(
                character_description=story.character_description_en,
                prompts=[page.prompt_en for page in story.pages],
                style=style,
                output_dir=run_dir / "images",
                seed=42,
            )
            image_paths = [Path(path) for path in paths]
            self._finish_step(
                progress,
                progress_path,
                step,
                start,
                {"count": len(image_paths), "paths": [str(path) for path in image_paths]},
            )
            return image_paths
        finally:
            image_generator.unload()
            self._clear_gpu_memory()

    def _generate_audio(
        self,
        story: StoryResult,
        uploaded_audio: Path,
        run_dir: Path,
        progress: dict[str, Any],
        progress_path: Path,
    ) -> list[Path]:
        step = "audio"
        start = self._start_step(progress, progress_path, step)
        voice_cloner = VoiceCloner(self.settings)
        try:
            voice_cloner.load()
            paths = voice_cloner.generate(
                reference_voice_path=uploaded_audio,
                pages=story.pages,
                output_dir=run_dir / "audio",
            )
            audio_paths = [Path(path) for path in paths]
            self._finish_step(
                progress,
                progress_path,
                step,
                start,
                {"count": len(audio_paths), "paths": [str(path) for path in audio_paths]},
            )
            return audio_paths
        finally:
            voice_cloner.unload()
            self._clear_gpu_memory()

    def _compose_video(
        self,
        story: StoryResult,
        image_paths: list[Path],
        audio_paths: list[Path],
        run_dir: Path,
        progress: dict[str, Any],
        progress_path: Path,
        bgm_path: str | Path | None,
    ) -> Path:
        step = "video"
        start = self._start_step(progress, progress_path, step)
        video_path = Path(
            self.video_composer.compose(
                images=image_paths,
                audios=audio_paths,
                texts=[page.text_cn for page in story.pages],
                title=story.title,
                output_path=run_dir / "storybook.mp4",
                bgm_path=bgm_path,
            )
        )
        self._finish_step(progress, progress_path, step, start, {"video": str(video_path)})
        return video_path

    def _compose_pdf(
        self,
        story: StoryResult,
        image_paths: list[Path],
        run_dir: Path,
        progress: dict[str, Any],
        progress_path: Path,
    ) -> Path:
        step = "pdf"
        start = self._start_step(progress, progress_path, step)
        pdf_path = Path(
            self.pdf_comp.compose(
                images=image_paths,
                texts=[page.text_cn for page in story.pages],
                title=story.title,
                output_path=run_dir / "storybook.pdf",
            )
        )
        self._finish_step(progress, progress_path, step, start, {"pdf": str(pdf_path)})
        return pdf_path

    def _start_step(self, progress: dict[str, Any], progress_path: Path, step: str) -> float:
        progress["steps"][step] = {
            "status": "running",
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._write_progress(progress_path, progress)
        return time.perf_counter()

    def _finish_step(
        self,
        progress: dict[str, Any],
        progress_path: Path,
        step: str,
        start: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        progress["steps"][step].update(
            {
                "status": "completed",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "gpu_peak_mb": self._gpu_peak_mb(),
                "completed_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        if extra:
            progress["steps"][step].update(extra)
        self._write_progress(progress_path, progress)

    def _write_progress(self, progress_path: Path, progress: dict[str, Any]) -> None:
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

    def _mark_running_steps_failed(self, progress: dict[str, Any], exc: Exception) -> None:
        for step in progress.get("steps", {}).values():
            if step.get("status") == "running":
                step.update(
                    {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "failed_at": datetime.now().isoformat(timespec="seconds"),
                        "gpu_peak_mb": self._gpu_peak_mb(),
                    }
                )

    def _new_run_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.settings.output_dir / timestamp

    def _reset_gpu_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _gpu_peak_mb(self) -> int:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.max_memory_allocated() / 1024 / 1024)

    def _clear_gpu_memory(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
