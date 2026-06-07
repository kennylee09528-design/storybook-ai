from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

from config import Settings, settings


class PDFComposer:
    def __init__(self, settings: Settings = settings) -> None:
        self.settings = settings
        self.page_width = 297
        self.page_height = 210
        self.font_family = "NotoSansSC"

    def compose(
        self,
        images: list[str | Path],
        texts: list[str],
        title: str,
        output_path: str | Path,
    ) -> str:
        if len(images) != len(texts):
            raise ValueError("images and texts must have the same length")
        if not images:
            raise ValueError("at least one image is required")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        pdf = FPDF(orientation="L", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=False)
        self._register_font(pdf)

        self._add_cover(pdf, Path(images[0]), title)
        for image, text in zip(images, texts):
            self._add_story_page(pdf, Path(image), text)
        self._add_back_cover(pdf)

        pdf.output(str(output_path))
        return str(output_path)

    def _register_font(self, pdf: FPDF) -> None:
        font_path = Path(self.settings.font_path)
        if not font_path.exists():
            raise FileNotFoundError(
                f"Chinese font not found: {font_path}. Run scripts/setup.sh to download NotoSansSC."
            )
        pdf.add_font(self.font_family, "", str(font_path))

    def _add_cover(self, pdf: FPDF, image_path: Path, title: str) -> None:
        pdf.add_page()
        self._place_image_cover(pdf, image_path)

        bar_height = 30
        y = (self.page_height - bar_height) / 2
        pdf.set_fill_color(0, 0, 0)
        pdf.set_alpha(0.55)
        pdf.rect(0, y, self.page_width, bar_height, "F")
        pdf.set_alpha(1)

        pdf.set_font(self.font_family, size=34)
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(0, y + 6)
        pdf.cell(self.page_width, 18, title, align="C")

    def _add_story_page(self, pdf: FPDF, image_path: Path, text: str) -> None:
        pdf.add_page()
        image_area_h = self.page_height * 0.75
        text_area_y = image_area_h
        text_area_h = self.page_height - image_area_h

        pdf.set_fill_color(255, 255, 255)
        pdf.rect(0, 0, self.page_width, self.page_height, "F")
        self._place_image_contain(pdf, image_path, 0, 0, self.page_width, image_area_h)

        pdf.set_fill_color(255, 255, 255)
        pdf.rect(0, text_area_y, self.page_width, text_area_h, "F")
        pdf.set_font(self.font_family, size=28)
        pdf.set_text_color(51, 51, 51)
        pdf.set_xy(18, text_area_y + 10)
        pdf.multi_cell(self.page_width - 36, 12, text, align="C")

    def _add_back_cover(self, pdf: FPDF) -> None:
        pdf.add_page()
        pdf.set_fill_color(255, 255, 255)
        pdf.rect(0, 0, self.page_width, self.page_height, "F")

        pdf.set_text_color(51, 51, 51)
        pdf.set_font(self.font_family, size=34)
        pdf.set_xy(0, 84)
        pdf.cell(self.page_width, 16, "— 全剧终 —", align="C")

        pdf.set_font(self.font_family, size=16)
        pdf.set_xy(0, 108)
        pdf.cell(self.page_width, 10, "本故事由AI生成", align="C")

    def _place_image_cover(self, pdf: FPDF, image_path: Path) -> None:
        self._place_image_cover_like(pdf, image_path, 0, 0, self.page_width, self.page_height)

    def _place_image_contain(
        self,
        pdf: FPDF,
        image_path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
    ) -> None:
        width_px, height_px = self._image_size(image_path)
        scale = min(max_w / width_px, max_h / height_px)
        draw_w = width_px * scale
        draw_h = height_px * scale
        draw_x = x + (max_w - draw_w) / 2
        draw_y = y + (max_h - draw_h) / 2
        pdf.image(str(image_path), x=draw_x, y=draw_y, w=draw_w, h=draw_h)

    def _place_image_cover_like(
        self,
        pdf: FPDF,
        image_path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
    ) -> None:
        width_px, height_px = self._image_size(image_path)
        scale = max(max_w / width_px, max_h / height_px)
        draw_w = width_px * scale
        draw_h = height_px * scale
        draw_x = x + (max_w - draw_w) / 2
        draw_y = y + (max_h - draw_h) / 2
        pdf.image(str(image_path), x=draw_x, y=draw_y, w=draw_w, h=draw_h)

    def _image_size(self, image_path: Path) -> tuple[int, int]:
        from PIL import Image

        with Image.open(image_path) as image:
            return image.size


if __name__ == "__main__":
    composer = PDFComposer(settings)
    sample_images = sorted(Path("storage/outputs/image_generator_test").glob("page_*.png"))
    sample_texts = [f"这是第 {index} 页的测试文案。" for index, _ in enumerate(sample_images, start=1)]
    if not sample_images:
        raise SystemExit("No sample images found in storage/outputs/image_generator_test")
    output = composer.compose(
        images=sample_images,
        texts=sample_texts,
        title="小橘猫森林冒险",
        output_path="storage/outputs/pdf_composer_test/storybook.pdf",
    )
    print(output)
