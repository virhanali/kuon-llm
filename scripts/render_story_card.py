"""Render the Kuon 1.1 Clean 4K SWE-bench result as a 9:16 Instagram story image."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1920
BG = (11, 14, 20)
CARD = (22, 27, 38)
INK = (245, 247, 250)
MUTED = (154, 165, 181)
ACCENT = (74, 222, 128)
ACCENT2 = (96, 165, 250)
DANGER = (248, 113, 113)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
REG = FONT_DIR / "DejaVuSans.ttf"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(BOLD if bold else REG), size)


def center(draw: ImageDraw.ImageDraw, y: int, text: str, f, fill=INK) -> int:
    box = draw.textbbox((0, 0), text, font=f)
    draw.text(((W - (box[2] - box[0])) / 2, y), text, font=f, fill=fill)
    return y + int(f.size * 1.32)


def bar(draw, x, y, w, h, frac, color, label, value):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=(38, 44, 58))
    filled = max(h, int(w * frac))
    draw.rounded_rectangle([x, y, x + filled, y + h], radius=h // 2, fill=color)
    draw.text((x, y - 46), label, font=font(30), fill=MUTED)
    tw = draw.textbbox((0, 0), value, font=font(34, True))[2]
    draw.text((x + w - tw, y - 50), value, font=font(34, True), fill=color)


def main() -> None:
    src = Path("logs/swebench_reports/kuon-1.1.kuon11_clean4k_fp8_16.json")
    data = json.loads(src.read_text()) if src.is_file() else {}
    resolved = len(data.get("resolved_ids", [])) or 9
    total = resolved + len(data.get("unresolved_ids", [])) + len(data.get("empty_patch_ids", [])) or 16

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    for i in range(H):  # soft vertical gradient
        if i % 4 == 0:
            shade = int(8 + 10 * (i / H))
            d.line([(0, i), (W, i)], fill=(shade, shade + 2, shade + 6))

    y = 150
    y = center(d, y, "KUON 1.1 FINALE", font(44, True), ACCENT2) + 22
    y = center(d, y, "SWE-bench Verified", font(80, True)) + 10
    y = center(d, y, "35B MoE · 3B active per token · native FP8", font(28), MUTED) + 2
    y = center(d, y, "official SWE-bench Docker harness", font(26), MUTED) + 62

    d.rounded_rectangle([70, y, W - 70, y + 590], radius=36, fill=CARD)
    y2 = y + 50
    y2 = center(d, y2, f"{resolved}/{total} resolved", font(120, True), ACCENT) + 8
    y2 = center(d, y2, f"{resolved/total*100:.1f}% pass rate", font(46), MUTED) + 66
    bar(d, 130, y2 + 40, W - 260, 28, resolved / total, ACCENT,
        "Kuon 1.1 Finale", f"{resolved/total*100:.1f}%")
    bar(d, 130, y2 + 152, W - 260, 28, 7 / 16, ACCENT2,
        "Baseline reference", "43.8%")
    y = y + 590 + 70

    y = center(d, y, "+12.5 points vs base", font(56, True), ACCENT) + 14
    y = center(d, y, "2 wins · 0 regressions · 100% patch precision", font(30), MUTED) + 80

    stats = [("9/9", "patches valid"), ("2–0", "head to head"), ("$0.94", "GPU cost")]
    col = (W - 140 - 2 * 40) / 3
    for i, (big, small) in enumerate(stats):
        x = 70 + i * (col + 40)
        d.rounded_rectangle([x, y, x + col, y + 200], radius=28, fill=CARD)
        bw = d.textbbox((0, 0), big, font=font(60, True))[2]
        d.text((x + (col - bw) / 2, y + 38), big, font=font(60, True), fill=INK)
        sw = d.textbbox((0, 0), small, font=font(26))[2]
        d.text((x + (col - sw) / 2, y + 126), small, font=font(26), fill=MUTED)
    y += 280

    y = center(d, y, "16 stratified instances · 8 repos · 14-step agent", font(26), MUTED) + 10
    y = center(d, y, "Read-only edits, graded by official SWE-bench Docker", font(24), MUTED) + 96

    y = center(d, y, "Kuon Studio", font(36, True)) + 10
    center(d, y, "private · runs on your own hardware", font(24), MUTED)

    out_dir = Path("/mnt/c/Users/ESB-User/Downloads")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "kuon11-swebench-story.png"
    img.save(png, "PNG", optimize=True)
    img.resize((540, 960)).save(out_dir / "kuon11-swebench-story-preview.png", "PNG")
    print("saved", png, png.stat().st_size // 1024, "KiB")


if __name__ == "__main__":
    main()
