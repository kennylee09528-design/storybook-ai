from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    llm_provider: Literal["deepseek", "minimax"] = Field(default="minimax", alias="LLM_PROVIDER")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.minimaxi.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="MiniMax-M2.7", alias="LLM_MODEL")

    storydiffusion_repo: Path = Path("/root/StoryDiffusion")
    storydiffusion_checkpoint: Path = Path("models/storydiffusion")
    voxcpm_model_path: Path = Path("models/voxcpm2")

    upload_dir: Path = Path("storage/uploads")
    output_dir: Path = Path("storage/outputs")
    font_path: Path = Path("assets/fonts/NotoSansSC-Regular.otf")

    story_pages_min: int = 6
    story_pages_max: int = 8
    image_width: int = 1024
    image_height: int = 768
    video_width: int = 1920
    video_height: int = 1080
    video_fps: int = 30
    page_seconds: float = 6.0

    cuda_device: str = "cuda:0"
    low_vram: bool = True

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
