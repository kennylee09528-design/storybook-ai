from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from config import settings
from pipeline.orchestrator import StorybookOrchestrator


THEME = "一只勇敢的小橘猫去森林冒险"


def ensure_reference_voice(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)

    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    try:
        wav = model.generate(
            text="(温柔的女声)这是一段测试语音，我是妈妈",
            cfg_value=2.0,
        )
        sample_rate = get_model_sample_rate(model)
        sf.write(path, normalize_waveform(wav), sample_rate)
    finally:
        del model
        clear_gpu_memory()

    return path


async def main() -> None:
    if not settings.llm_api_key:
        raise RuntimeError("Please set LLM_API_KEY before running the end-to-end pipeline test.")

    settings.ensure_dirs()
    reset_gpu_peak()

    voice_path = ensure_reference_voice(settings.upload_dir / "test_voice.wav")
    orchestrator = StorybookOrchestrator(settings)

    start = time.perf_counter()
    result = await orchestrator.generate(voice_path=voice_path, theme=THEME)
    total_elapsed = time.perf_counter() - start

    progress = json.loads(Path(result["progress"]).read_text(encoding="utf-8"))
    video_path = Path(result["video"])
    pdf_path = Path(result["pdf"])
    video_size_mb = video_path.stat().st_size / 1024 / 1024 if video_path.exists() else 0
    pdf_size_mb = pdf_path.stat().st_size / 1024 / 1024 if pdf_path.exists() else 0

    print("Pipeline completed")
    print(f"Theme: {THEME}")
    print(f"Total elapsed seconds: {total_elapsed:.3f}")
    print(f"GPU peak MB: {gpu_peak_mb()}")
    print(f"Output video: {video_path}")
    print(f"Output video size MB: {video_size_mb:.2f}")
    print(f"Output PDF: {pdf_path}")
    print(f"Output PDF size MB: {pdf_size_mb:.2f}")
    print("Step timings:")
    for step, info in progress.get("steps", {}).items():
        elapsed = info.get("elapsed_seconds", 0)
        peak = info.get("gpu_peak_mb", 0)
        status = info.get("status", "unknown")
        print(f"  - {step}: {status}, {elapsed}s, gpu_peak={peak}MB")


def get_model_sample_rate(model: Any) -> int:
    tts_model = getattr(model, "tts_model", None)
    sample_rate = getattr(tts_model, "sample_rate", None)
    if sample_rate is None:
        sample_rate = getattr(model, "sample_rate", None)
    if sample_rate is None:
        raise RuntimeError("Cannot determine VoxCPM2 sample rate from model.tts_model.sample_rate")
    return int(sample_rate)


def normalize_waveform(wav: Any) -> np.ndarray:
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


def reset_gpu_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated() / 1024 / 1024)


def clear_gpu_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if __name__ == "__main__":
    asyncio.run(main())
