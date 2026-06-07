from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, UploadFile

from config import settings
from pipeline.orchestrator import StorybookOrchestrator


app = FastAPI(title="AI Storybook Generator")


@app.on_event("startup")
async def startup() -> None:
    settings.ensure_dirs()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/generate")
async def generate_storybook(
    theme: str = Form(...),
    voice_sample: UploadFile = File(...),
) -> dict[str, str]:
    upload_path = settings.upload_dir / f"{uuid4()}_{voice_sample.filename}"
    upload_path.write_bytes(await voice_sample.read())

    orchestrator = StorybookOrchestrator(settings)
    return await orchestrator.run(theme=theme, reference_audio=Path(upload_path))

