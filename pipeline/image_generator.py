from __future__ import annotations

import gc
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from config import Settings, settings
from pipeline.story_generator import Story


class StoryDiffusionRuntimeError(RuntimeError):
    pass


class ConsistentSelfAttentionProcessor(torch.nn.Module):
    def __init__(self, state: dict[str, Any], fallback_processor: Any, id_length: int = 1) -> None:
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Consistent self-attention requires PyTorch 2.0 or newer.")

        self.state = state
        self.fallback_processor = fallback_processor
        self.id_length = id_length
        self.total_length = id_length + 1
        self.id_bank: dict[int, list[torch.Tensor]] = {}

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is not None:
            return self.fallback_processor(attn, hidden_states, encoder_hidden_states, attention_mask, temb)

        state = self.state
        height = state["height"]
        width = state["width"]

        if state["attn_count"] == 0 and state["cur_step"] == 0:
            state["indices1024"], state["indices4096"] = state["cal_attn_indices"](
                self.total_length,
                self.id_length,
                state["sa32"],
                state["sa64"],
                height,
                width,
                device=state["device"],
                dtype=state["dtype"],
            )

        indices = (
            state["indices1024"]
            if hidden_states.shape[1] == (height // 32) * (width // 32)
            else state["indices4096"]
        )

        if state["write"]:
            self._write_bank(hidden_states, indices, state["cur_step"])
            output = self._attention(attn, hidden_states, None, attention_mask, temb)
        else:
            output = self._read_bank(attn, hidden_states, indices, attention_mask, temb)

        state["attn_count"] += 1
        if state["attn_count"] == state["total_count"]:
            state["attn_count"] = 0
            state["cur_step"] += 1

        return output

    def _write_bank(self, hidden_states: torch.Tensor, indices: list[Any], step: int) -> None:
        if not indices:
            return

        _, _, channel = hidden_states.shape
        selected = hidden_states[:, indices[0], :].reshape(2, -1, channel).detach().clone()
        self.id_bank[step] = [selected.cpu()]

    def _read_bank(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        indices: list[Any],
        attention_mask: torch.Tensor | None,
        temb: torch.Tensor | None,
    ) -> torch.Tensor:
        state = self.state
        step = state["cur_step"]
        if step not in self.id_bank or step < 1:
            return self._attention(attn, hidden_states, None, attention_mask, temb)

        use_consistency = random.random() > (0.3 if step < 20 else 0.1)
        if not use_consistency or not indices:
            return self._attention(attn, hidden_states, None, attention_mask, temb)

        _, nums_token, channel = hidden_states.shape
        hidden_states = hidden_states.reshape(2, -1, nums_token, channel)
        bank = [tensor.to(state["device"], dtype=state["dtype"]) for tensor in self.id_bank[step]]
        encoder_hidden_states = torch.cat(bank + [hidden_states[:, 0, :, :]], dim=1)
        hidden_states[:, 0, :, :] = self._attention(
            attn,
            hidden_states[:, 0, :, :],
            encoder_hidden_states,
            None,
            temb,
        )
        return hidden_states.reshape(-1, nums_token, channel)

    def _attention(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        temb: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, channel = hidden_states.shape

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor

    def clear(self) -> None:
        self.id_bank.clear()


class ImageGenerator:
    def __init__(self, settings: Settings = settings) -> None:
        self.settings = settings
        self.pipe: Any | None = None
        self.attn_processors: dict[str, Any] = {}
        self.state: dict[str, Any] = {}
        self.styles: dict[str, tuple[str, str]] = {}
        self.default_style = "Japanese Anime"
        self.negative_prompt = (
            "low quality, worst quality, lowres, blurry, deformed, bad anatomy, "
            "extra limbs, watermark, signature, text"
        )

    def load(self) -> None:
        self._prepare_storydiffusion_imports()

        from diffusers import DDIMScheduler, StableDiffusionXLPipeline
        from utils.gradio_utils import AttnProcessor2_0, cal_attn_indice_xl_effcient_memory
        from utils.style_template import styles

        self.styles = styles
        self.default_style = "Japanese Anime" if "Japanese Anime" in styles else next(iter(styles), "")

        self.state = {
            "attn_count": 0,
            "total_count": 0,
            "cur_step": 0,
            "write": True,
            "sa32": 0.5,
            "sa64": 0.5,
            "height": self.settings.image_height,
            "width": self.settings.image_width,
            "device": self.settings.cuda_device if torch.cuda.is_available() else "cpu",
            "dtype": torch.float16,
            "indices1024": [],
            "indices4096": [],
            "cal_attn_indices": cal_attn_indice_xl_effcient_memory,
        }

        model_path = str(self.settings.storydiffusion_checkpoint)
        if not Path(model_path).exists():
            model_path = "stabilityai/stable-diffusion-xl-base-1.0"

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16,
            "use_safetensors": True,
        }
        if model_path.startswith("stabilityai/"):
            load_kwargs["variant"] = "fp16"
        self.pipe = StableDiffusionXLPipeline.from_pretrained(model_path, **load_kwargs)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.enable_attention_slicing()
        self.pipe.enable_vae_slicing()
        if getattr(self.pipe, "vae", None) is not None and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()

        if hasattr(self.pipe, "enable_freeu"):
            self.pipe.enable_freeu(s1=0.6, s2=0.4, b1=1.1, b2=1.2)

        self._install_attention_processors(AttnProcessor2_0)

        if self.settings.low_vram and hasattr(self.pipe, "enable_sequential_cpu_offload"):
            self.pipe.enable_sequential_cpu_offload()
        elif hasattr(self.pipe, "enable_model_cpu_offload"):
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe = self.pipe.to(self.state["device"])

    def unload(self) -> None:
        self._clear_attention_banks()
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        self.attn_processors.clear()
        self.state.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def generate(
        self,
        character_description: str,
        prompts: list[str],
        style: str,
        output_dir: str | Path,
        seed: int = 42,
    ) -> list[str]:
        if self.pipe is None:
            self.load()
        if not prompts:
            return []

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self._clear_attention_banks()

        saved_paths: list[str] = []
        for index, prompt in enumerate(prompts, start=1):
            self._seed_everything(seed)
            self.state["write"] = index == 1
            self.state["cur_step"] = 0
            self.state["attn_count"] = 0

            full_prompt = self._build_prompt(character_description, prompt, style)
            styled_prompt, negative_prompt = self._apply_style(style, full_prompt, self.negative_prompt)

            generator_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(seed)

            with torch.inference_mode():
                image = self.pipe(
                    styled_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=50,
                    guidance_scale=5.0,
                    height=self.settings.image_height,
                    width=self.settings.image_width,
                    generator=generator,
                ).images[0]

            image_path = output_path / f"page_{index:03d}.png"
            image.save(image_path)
            saved_paths.append(str(image_path))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return saved_paths

    def generate_story(self, story: Story, output_dir: Path, style: str = "watercolor", seed: int = 42) -> list[Path]:
        image_dir = output_dir / "images"
        paths = self.generate(
            character_description=story.character_description,
            prompts=[page.image_prompt for page in story.pages],
            style=style,
            output_dir=image_dir,
            seed=seed,
        )
        return [Path(path) for path in paths]

    def _prepare_storydiffusion_imports(self) -> None:
        repo = Path("/root/StoryDiffusion")
        if self.settings.storydiffusion_repo:
            repo = Path(self.settings.storydiffusion_repo)
        if not repo.exists():
            raise StoryDiffusionRuntimeError(
                f"StoryDiffusion repo not found at {repo}. Clone https://github.com/HVision-NKU/StoryDiffusion there first."
            )
        repo_str = str(repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    def _install_attention_processors(self, fallback_processor_cls: Any) -> None:
        if self.pipe is None:
            raise StoryDiffusionRuntimeError("Pipeline is not loaded")

        attn_processors: dict[str, Any] = {}
        total_count = 0
        for name in self.pipe.unet.attn_processors.keys():
            cross_attention_dim = None if name.endswith("attn1.processor") else self.pipe.unet.config.cross_attention_dim
            if cross_attention_dim is None and name.startswith("up_blocks"):
                attn_processors[name] = ConsistentSelfAttentionProcessor(
                    state=self.state,
                    fallback_processor=fallback_processor_cls(),
                    id_length=1,
                )
                total_count += 1
            else:
                attn_processors[name] = fallback_processor_cls()

        self.state["total_count"] = total_count
        self.attn_processors = attn_processors
        self.pipe.unet.set_attn_processor(attn_processors)

    def _clear_attention_banks(self) -> None:
        if self.pipe is None:
            return
        for processor in self.pipe.unet.attn_processors.values():
            if isinstance(processor, ConsistentSelfAttentionProcessor):
                processor.clear()

    def _build_prompt(self, character_description: str, prompt: str, style: str) -> str:
        if prompt.startswith(character_description):
            return prompt
        return f"{character_description}, {prompt}, {style} children's picture book illustration, no text in image"

    def _apply_style(self, style: str, prompt: str, negative_prompt: str) -> tuple[str, str]:
        if not self.styles:
            return prompt, negative_prompt
        style_name = style if style in self.styles else self.default_style
        positive_template, style_negative = self.styles.get(style_name, ("{prompt}", ""))
        return positive_template.replace("{prompt}", prompt), f"{style_negative} {negative_prompt}".strip()

    def _seed_everything(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)


class StoryDiffusionImageGenerator(ImageGenerator):
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if args and isinstance(args[0], Story):
            story = args[0]
            output_dir = args[1]
            return self.generate_story(story=story, output_dir=Path(output_dir))
        return super().generate(*args, **kwargs)


if __name__ == "__main__":
    generator = ImageGenerator(settings)
    prompts = [
        "A brave little orange kitten steps onto a forest path at sunrise, warm mood",
        "A brave little orange kitten crosses a sparkling stream on smooth stones, exciting mood",
        "A brave little orange kitten shares berries with tiny forest friends, tender mood",
    ]
    try:
        generator.load()
        results = generator.generate(
            character_description="A cute orange kitten with big green eyes and a red scarf",
            prompts=prompts,
            style="watercolor",
            output_dir=Path("storage/outputs/image_generator_test"),
            seed=42,
        )
        print("\n".join(results))
    finally:
        generator.unload()
