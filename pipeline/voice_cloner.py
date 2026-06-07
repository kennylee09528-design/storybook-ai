from __future__ import annotations

import gc
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from pydub import AudioSegment

from config import Settings, settings
from pipeline.story_generator import Story, StoryPage


MOOD_INSTRUCTIONS = {
    "warm": "(温柔慈爱的语气)",
    "exciting": "(兴奋活泼的语气)",
    "peaceful": "(平静舒缓的语气)",
    "funny": "(俏皮有趣的语气)",
    "tender": "(温柔轻声的语气)",
}


class VoiceCloner:
    def __init__(self, settings: Settings = settings) -> None:
        self.settings = settings
        self.model: Any | None = None

    def load(self) -> None:
        from voxcpm import VoxCPM

        model_name_or_path = "openbmb/VoxCPM2"
        local_model_path = Path(self.settings.voxcpm_model_path)
        if local_model_path.exists() and any(local_model_path.iterdir()):
            model_name_or_path = str(local_model_path)

        self.model = VoxCPM.from_pretrained(model_name_or_path, load_denoiser=False)

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def generate(
        self,
        reference_voice_path: str | Path,
        pages: list[StoryPage] | list[dict[str, Any]],
        output_dir: str | Path,
    ) -> list[str]:
        if self.model is None:
            self.load()

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        reference_wav_path = self._prepare_reference_wav(Path(reference_voice_path), output_path)
        sample_rate = self._get_sample_rate()

        audio_paths: list[str] = []
        for index, page in enumerate(pages, start=1):
            text = self._page_text(page)
            mood = self._page_mood(page)
            instruction = MOOD_INSTRUCTIONS.get(mood, MOOD_INSTRUCTIONS["warm"])
            tts_text = f"{instruction}{text}"

            wav = self.model.generate(
                text=tts_text,
                reference_wav_path=str(reference_wav_path),
                cfg_value=2.0,
                inference_timesteps=10,
            )

            audio_path = output_path / f"audio_{index:03d}.wav"
            sf.write(audio_path, self._normalize_waveform(wav), sample_rate)
            audio_paths.append(str(audio_path))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return audio_paths

    def synthesize(self, story: Story, reference_audio: Path, output_dir: Path) -> list[Path]:
        audio_dir = output_dir / "audio"
        paths = self.generate(
            reference_voice_path=reference_audio,
            pages=story.pages,
            output_dir=audio_dir,
        )
        return [Path(path) for path in paths]

    def _prepare_reference_wav(self, input_path: Path, output_dir: Path) -> Path:
        if not input_path.exists():
            raise FileNotFoundError(f"Reference voice file not found: {input_path}")

        suffix = input_path.suffix.lower()
        wav_path = output_dir / "reference_voice.wav"

        if suffix == ".wav":
            if input_path.resolve() != wav_path.resolve():
                shutil.copy2(input_path, wav_path)
            return wav_path

        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1)
        audio.export(wav_path, format="wav")
        return wav_path

    def _get_sample_rate(self) -> int:
        if self.model is None:
            raise RuntimeError("VoxCPM2 model is not loaded")

        tts_model = getattr(self.model, "tts_model", None)
        sample_rate = getattr(tts_model, "sample_rate", None)
        if sample_rate is None:
            sample_rate = getattr(self.model, "sample_rate", None)
        if sample_rate is None:
            raise RuntimeError("Cannot determine VoxCPM2 sample rate from model.tts_model.sample_rate")
        return int(sample_rate)

    def _normalize_waveform(self, wav: Any) -> np.ndarray:
        if isinstance(wav, dict):
            for key in ("wav", "audio", "waveform"):
                if key in wav and wav[key] is not None:
                    wav = wav[key]
                    break
        if isinstance(wav, (list, tuple)) and wav:
            wav = wav[0]
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().float().cpu().numpy()
        wav = np.asarray(wav)
        if wav.ndim > 1:
            wav = np.squeeze(wav)
        return wav.astype(np.float32)

    def _page_text(self, page: StoryPage | dict[str, Any]) -> str:
        if isinstance(page, dict):
            text = page.get("text_cn") or page.get("text")
        else:
            text = page.text_cn
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each page must provide non-empty text_cn")
        return text.strip()

    def _page_mood(self, page: StoryPage | dict[str, Any]) -> str:
        if isinstance(page, dict):
            mood = page.get("mood", "warm")
        else:
            mood = page.mood
        return str(mood).strip() or "warm"


class VoxCPMVoiceCloner(VoiceCloner):
    pass


if __name__ == "__main__":
    demo_pages = [
        StoryPage(1, "小橘猫轻轻走进森林，树叶在阳光下闪闪发亮。", "demo prompt", "warm"),
        StoryPage(2, "忽然，一阵风吹来，小橘猫勇敢地追着会发光的叶子跑。", "demo prompt", "exciting"),
        StoryPage(3, "夜晚到了，小橘猫靠在妈妈身边，安心地闭上眼睛。", "demo prompt", "tender"),
    ]

    cloner = VoiceCloner(settings)
    try:
        cloner.load()
        results = cloner.generate(
            reference_voice_path=Path("storage/uploads/test_voice.wav"),
            pages=demo_pages,
            output_dir=Path("storage/outputs/voice_cloner_test"),
        )
        print("\n".join(results))
    finally:
        cloner.unload()
