from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from config import Settings, settings

Mood = Literal["warm", "exciting", "peaceful", "funny", "tender"]


@dataclass
class StoryPage:
    page_number: int
    text_cn: str
    prompt_en: str
    mood: Mood

    @property
    def page(self) -> int:
        return self.page_number

    @property
    def text(self) -> str:
        return self.text_cn

    @property
    def image_prompt(self) -> str:
        return self.prompt_en


@dataclass
class StoryResult:
    title: str
    character_description_en: str
    pages: list[StoryPage]

    @property
    def theme(self) -> str:
        return self.title

    @property
    def character_description(self) -> str:
        return self.character_description_en


Story = StoryResult


class StoryGenerator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(
        self,
        theme: str,
        num_pages: int = 6,
        style: str = "watercolor",
    ) -> StoryResult:
        if not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required to call MiniMax story generation API")

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                content = await self._call_minimax(theme=theme, num_pages=num_pages, style=style)
                return self._parse_story_json(content=content, num_pages=num_pages)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, httpx.HTTPError) as exc:
                last_error = exc
                if attempt == 3:
                    break

        raise RuntimeError("MiniMax failed to return a valid structured story after 3 attempts") from last_error

    async def _call_minimax(self, theme: str, num_pages: int, style: str) -> str:
        endpoint = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": self._build_system_prompt()},
                {"role": "user", "content": self._build_user_prompt(theme, num_pages, style)},
            ],
        }

        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {self.settings.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"]

    def _build_system_prompt(self) -> str:
        return (
            "You are a senior children's picture-book writer and image prompt designer.\n"
            "Return strict JSON only. Do not wrap the output in markdown or code fences.\n"
            "The story must have a clear beginning, development, turning point, and ending.\n"
            "The audience is children aged 3-8. Chinese page text must be gentle, vivid, and easy to read.\n"
            "Every page prompt_en must start with the exact same character_description_en, because "
            "StoryDiffusion uses this prefix for cross-page character consistency.\n"
            "character_description_en must be concrete and visual, for example: "
            "\"A cute orange kitten with big green eyes and a red scarf\".\n"
            "Allowed mood values are: warm, exciting, peaceful, funny, tender.\n"
            "Output schema:\n"
            "{\n"
            '  "title": "中文标题",\n'
            '  "character_description_en": "English character description",\n'
            '  "pages": [\n'
            "    {\n"
            '      "page_number": 1,\n'
            '      "text_cn": "中文故事文案，1-2句",\n'
            '      "prompt_en": "English image prompt starting with character_description_en",\n'
            '      "mood": "warm"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def _build_user_prompt(self, theme: str, num_pages: int, style: str) -> str:
        return (
            f"Theme: {theme}\n"
            f"Number of pages: {num_pages}\n"
            f"Image style: {style}\n"
            "Please create one complete children's picture-book story. "
            "Each text_cn should contain 1-2 short Chinese sentences. "
            "Each prompt_en should be in English, include the requested style, scene details, mood, "
            "storybook illustration quality, and no text in image."
        )

    def _parse_story_json(self, content: str, num_pages: int) -> StoryResult:
        cleaned = self._clean_response_content(content)
        raw = json.loads(cleaned)

        title = self._require_str(raw, "title")
        character_description_en = self._require_str(raw, "character_description_en")
        pages_raw = raw.get("pages")
        if not isinstance(pages_raw, list):
            raise ValueError("pages must be a list")
        if len(pages_raw) != num_pages:
            raise ValueError(f"pages must contain exactly {num_pages} items")

        pages = [
            self._parse_page(item, index + 1, character_description_en)
            for index, item in enumerate(pages_raw)
        ]
        return StoryResult(title=title, character_description_en=character_description_en, pages=pages)

    def _parse_page(self, item: Any, expected_page: int, character_description_en: str) -> StoryPage:
        if not isinstance(item, dict):
            raise ValueError("each page must be an object")

        page_number = item.get("page_number")
        if page_number != expected_page:
            raise ValueError(f"page_number must be {expected_page}")

        text_cn = self._require_str(item, "text_cn")
        prompt_en = self._require_str(item, "prompt_en")
        mood = self._require_str(item, "mood")

        if mood not in {"warm", "exciting", "peaceful", "funny", "tender"}:
            raise ValueError(f"invalid mood: {mood}")
        if not prompt_en.startswith(character_description_en):
            raise ValueError("prompt_en must start with character_description_en exactly")

        return StoryPage(
            page_number=page_number,
            text_cn=text_cn,
            prompt_en=prompt_en,
            mood=mood,  # type: ignore[arg-type]
        )

    def _require_str(self, data: dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    def _clean_response_content(self, content: str) -> str:
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        content = re.sub(r"^```json\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        return content.strip()


async def _main() -> None:
    result = await StoryGenerator(settings).generate("一只勇敢的小橘猫去森林冒险")
    print(json.dumps(result, default=lambda obj: obj.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
