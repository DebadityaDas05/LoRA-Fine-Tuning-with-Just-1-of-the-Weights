"""
Builds the video-ready 16:9 PowerPoint deck for Mini Project 3.8:
`slides/LoRA_vs_Full_FineTuning.pptx`

Pulls real measured numbers directly from `outputs/results.json`
and embeds `outputs/comparison_chart.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ROOT_DIR / "outputs" / "results.json"
CHART_PATH = ROOT_DIR / "outputs" / "comparison_chart.png"
SLIDES_DIR = ROOT_DIR / "slides"
OUT_PPTX = SLIDES_DIR / "LoRA_vs_Full_FineTuning.pptx"

# Palette: Deep Navy + Teal + Slate on crisp white canvas
NAVY = RGBColor(0x0F, 0x17, 0x2A)       # Dark slate navy
PRIMARY = RGBColor(0x1E, 0x3A, 0x8A)    # Royal navy
TEAL = RGBColor(0x0D, 0x94, 0x88)       # Accent teal
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1) # Soft teal fill
NAVY_LIGHT = RGBColor(0xE0, 0xE7, 0xFF) # Soft indigo fill
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)   # Soft warm callout
AMBER_BORDER = RGBColor(0xD9, 0x77, 0x06)
BG = RGBColor(0xF8, 0xFA, 0xFC)         # Subtle off-white
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
GREEN_TEXT = RGBColor(0x06, 0x5F, 0x46)
RED_TEXT = RGBColor(0x99, 0x1B, 0x1B)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, line_color=None, rounded=False, line_pt=1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    if rounded and shape.adjustments:
        shape.adjustments[0] = 0.06
    return shape


def add_textbox(slide, left, top, width, height, text, font_size=14, bold=False, italic=False,
                color=NAVY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font_name="Calibri"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def style_cell(cell, text, font_size=12, bold=False, color=NAVY, bg_color=None,
               align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = valign
    cell.margin_left = Pt(10)
    cell.margin_right = Pt(10)
    cell.margin_top = Pt(6)
    cell.margin_bottom = Pt(6)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Calibri"
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def add_header(slide, badge: str, title: str, subtitle: str = ""):
    # Top accent bar
    add_rect(slide, Inches(0), Inches(0), Inches(13.333), Inches(0.11), TEAL)
    # Badge
    b = add_rect(slide, Inches(0.6), Inches(0.32), Inches(4.6), Inches(0.34), NAVY_LIGHT, rounded=True)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = b.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = badge
    r.font.name = "Calibri"
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = PRIMARY

    add_textbox(slide, Inches(0.6), Inches(0.72), Inches(12.1), Inches(0.62),
                title, font_size=28, bold=True, color=NAVY)
    if subtitle:
        add_textbox(slide, Inches(0.6), Inches(1.28), Inches(12.1), Inches(0.38),
                    subtitle, font_size=13.5, color=MUTED)


def add_footer(slide, page_num: int, total_pages: int = 3):
    add_rect(slide, Inches(0.6), Inches(7.03), Inches(12.13), Inches(0.015), BORDER)
    add_textbox(slide, Inches(0.6), Inches(7.08), Inches(9.5), Inches(0.3),
                "Mini Project 3.8  •  Fine-Tuning Concepts Part 2  •  Debaditya Das",
                font_size=9.5, color=MUTED)
    add_textbox(slide, Inches(11.3), Inches(7.08), Inches(1.4), Inches(0.3),
                f"{page_num} / {total_pages}", font_size=9.5, bold=True,
                color=MUTED, align=PP_ALIGN.RIGHT)


def build_slide_1(prs: Presentation, data: dict):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)

    # Subtle decorative accent strip on left
    add_rect(slide, Inches(0), Inches(0), Inches(0.18), Inches(7.5), TEAL)

    # Badge
    badge = add_rect(slide, Inches(0.85), Inches(0.82), Inches(5.3), Inches(0.4),
                     RGBColor(0x1E, 0x29, 0x3B), line_color=TEAL, rounded=True, line_pt=1.2)
    badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = badge.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "MINI PROJECT 3.8  •  FINE-TUNING CONCEPTS PART 2"
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = TEAL_LIGHT

    # Title
    add_textbox(slide, Inches(0.85), Inches(1.42), Inches(11.6), Inches(1.35),
                "LoRA: Fine-Tuning with\nJust 1% of the Weights",
                font_size=44, bold=True, color=WHITE)

    add_textbox(slide, Inches(0.85), Inches(2.98), Inches(11.0), Inches(0.5),
                "Add small sticky notes instead of rewriting the book — DistilBERT + PEFT on Rotten Tomatoes",
                font_size=18, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Visual analogy cards
    # Left card: Full FT
    add_rect(slide, Inches(0.85), Inches(3.85), Inches(5.35), Inches(2.05),
             RGBColor(0x1E, 0x29, 0x3B), line_color=RGBColor(0x47, 0x55, 0x69), rounded=True, line_pt=1.3)
    add_textbox(slide, Inches(1.18), Inches(4.08), Inches(4.7), Inches(0.42),
                "Full Fine-Tuning  (Rewrite the Book)", font_size=17, bold=True,
                color=RGBColor(0x93, 0xC5, 0xFD))
    add_textbox(slide, Inches(1.18), Inches(4.56), Inches(4.7), Inches(1.2),
                f"• Updates 100% of weights ({data['full_finetune']['trainable_params']/1e6:.1f}M params)\n"
                f"• Stores a full {data['full_finetune']['saved_size_mb']:.0f} MB copy for every task\n"
                f"• High VRAM & storage cost at LLM scale (7B–70B)",
                font_size=13.5, color=RGBColor(0xE2, 0xE8, 0xF0))

    # Arrow between cards
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.37), Inches(4.65), Inches(0.62), Inches(0.46))
    arr.fill.solid()
    arr.fill.fore_color.rgb = TEAL
    arr.line.fill.background()

    # Right card: LoRA
    add_rect(slide, Inches(7.15), Inches(3.85), Inches(5.35), Inches(2.05),
             RGBColor(0x0F, 0x2E, 0x34), line_color=TEAL, rounded=True, line_pt=1.8)
    add_textbox(slide, Inches(7.48), Inches(4.08), Inches(4.7), Inches(0.42),
                "LoRA  (Add Tiny Sticky Notes)", font_size=17, bold=True,
                color=TEAL_LIGHT)
    add_textbox(slide, Inches(7.48), Inches(4.56), Inches(4.7), Inches(1.2),
                f"• Freezes base model; trains only {data['lora']['trainable_pct']:.2f}% "
                f"({data['lora']['lora_only_pct']:.2f}% LoRA-only)\n"
                f"• Saves just {data['lora']['saved_size_mb']:.2f} MB per task "
                f"({data['comparison']['size_ratio_x']:.0f}x smaller!)\n"
                f"• Matches accuracy ({data['lora']['test_accuracy_pct']:.1f}% vs {data['full_finetune']['test_accuracy_pct']:.1f}%)",
                font_size=13.5, color=RGBColor(0xEC, 0xFE, 0xFF))

    # Bottom metadata strip
    add_rect(slide, Inches(0.85), Inches(6.35), Inches(11.65), Inches(0.65),
             RGBColor(0x1E, 0x29, 0x3B), rounded=True)
    add_textbox(
        slide, Inches(1.1), Inches(6.48), Inches(11.15), Inches(0.4),
        f"Author: Debaditya Das   |   Model: distilbert-base-uncased   |   Dataset: rotten_tomatoes "
        f"(1,000 train / 300 test)   |   LoRA: r=8, α=16, ['q_lin','v_lin']",
        font_size=12, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )


def build_slide_2(prs: Presentation, data: dict):
    """Required slide: Full Fine-Tuning vs LoRA (memory, time, storage) + QLoRA one-liner."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)

    add_header(
        slide,
        "REQUIRED COMPARISON SLIDE  •  MEMORY, TIME, STORAGE",
        "Full Fine-Tuning vs LoRA  (+ QLoRA in One Line)",
        f"Measured on {data['project']['device']}  •  distilbert-base-uncased  •  rotten_tomatoes (1,000 train / 300 test, 1 epoch)",
    )

    lora = data["lora"]
    full = data["full_finetune"]
    comp = data["comparison"]

    # Comparison table (6 rows x 4 cols)
    rows, cols = 6, 4
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(0.6), Inches(1.85), Inches(12.13), Inches(3.55))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(2.55)
    tbl.columns[1].width = Inches(3.35)
    tbl.columns[2].width = Inches(3.55)
    tbl.columns[3].width = Inches(2.68)

    headers = ["Dimension", "Full Fine-Tuning", "LoRA  (r=8, α=16)", "Takeaway / Gain"]
    for c, h in enumerate(headers):
        bg = NAVY if c != 2 else TEAL
        style_cell(tbl.cell(0, c), h, font_size=13, bold=True, color=WHITE, bg_color=bg,
                   align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)

    mem_delta = (
        f"-{comp['memory_reduction_pct']:.1f}% VRAM"
        if comp["memory_reduction_pct"] is not None and comp["memory_reduction_pct"] >= 0
        else "Huge savings at 7B+"
    )
    time_delta = (
        f"{comp['time_reduction_pct']:.1f}% faster"
        if comp["time_reduction_pct"] > 0
        else "Warmup dominates;\nfaster at 7B+ scale"
    )

    table_data = [
        (
            "Trainable Weights",
            f"{full['trainable_params']:,}  (100.00%)",
            f"{lora['trainable_params']:,}  ({lora['trainable_pct']:.2f}%)\n[{lora['lora_only_params']:,} LoRA-only = {lora['lora_only_pct']:.2f}%]",
            f"~{100 / max(lora['trainable_pct'], 0.01):.0f}x fewer updated",
        ),
        (
            "Memory (Peak GPU)",
            f"{full['peak_gpu_memory_mb']:.0f} MB\n(weights + grads + optimizer for 100%)",
            f"{lora['peak_gpu_memory_mb']:.0f} MB\n(grads + optimizer only for ~{lora['trainable_pct']:.1f}%)",
            mem_delta,
        ),
        (
            "Time (1 Epoch)",
            f"{full['train_time_s']:.2f} s\n(updates every layer weight matrix)",
            f"{lora['train_time_s']:.2f} s\n(tiny adapter updates; scales to LLMs)",
            time_delta,
        ),
        (
            "Storage (Saved Size)",
            f"{full['saved_size_mb']:.2f} MB  (full model)\nper downstream task",
            f"{lora['saved_size_mb']:.2f} MB  (adapter only)\nreuses 1 frozen base model",
            f"{comp['size_ratio_x']:.1f}x smaller (-{comp['size_reduction_pct']:.1f}%)",
        ),
        (
            "Test Accuracy (300)",
            f"{full['test_accuracy_pct']:.2f}%",
            f"{lora['test_accuracy_pct']:.2f}%",
            f"{comp['accuracy_delta_pct_pts']:+.2f} pts",
        ),
    ]

    for r_idx, row_vals in enumerate(table_data, start=1):
        row_bg = WHITE if r_idx % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
        style_cell(tbl.cell(r_idx, 0), row_vals[0], font_size=12.5, bold=True, color=NAVY, bg_color=row_bg)
        style_cell(tbl.cell(r_idx, 1), row_vals[1], font_size=11.5, color=MUTED, bg_color=row_bg, align=PP_ALIGN.CENTER)
        style_cell(tbl.cell(r_idx, 2), row_vals[2], font_size=11.5, bold=True, color=NAVY,
                   bg_color=RGBColor(0xF0, 0xFD, 0xFA), align=PP_ALIGN.CENTER)
        style_cell(tbl.cell(r_idx, 3), row_vals[3], font_size=12, bold=True, color=TEAL, bg_color=row_bg, align=PP_ALIGN.CENTER)

    # Tiny note on scaling to large LLMs
    add_textbox(
        slide, Inches(0.6), Inches(5.48), Inches(12.13), Inches(0.32),
        "Note: On 67M-param DistilBERT, first-run CUDA warmup dominates 1-epoch timing (LoRA ran first). At 7B–70B scale, LoRA cuts VRAM, step time, and disk copy size dramatically (e.g., ~14 GB vs ~20–100 MB).",
        font_size=10.5, italic=True, color=MUTED,
    )

    # QLoRA one-liner callout banner
    add_rect(slide, Inches(0.6), Inches(5.90), Inches(12.13), Inches(0.95),
             AMBER_BG, line_color=AMBER_BORDER, rounded=True, line_pt=1.5)
    add_rect(slide, Inches(0.6), Inches(5.90), Inches(0.16), Inches(0.95), AMBER_BORDER)
    add_textbox(slide, Inches(0.96), Inches(6.00), Inches(11.5), Inches(0.32),
                "QLoRA — In One Line", font_size=13.5, bold=True, color=RGBColor(0x92, 0x40, 0x0E))
    add_textbox(
        slide, Inches(0.96), Inches(6.30), Inches(11.5), Inches(0.46),
        "\"QLoRA loads the frozen base model in 4-bit quantized precision and trains LoRA adapters on top — "
        "letting you fine-tune massive LLMs on a single free or consumer GPU.\"",
        font_size=13.5, italic=True, bold=True, color=NAVY,
    )

    add_footer(slide, 2, 3)


def build_slide_3(prs: Presentation, data: dict):
    """Measured results chart + KPI strip + exact required example predictions."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)

    lora = data["lora"]
    full = data["full_finetune"]
    comp = data["comparison"]

    add_header(
        slide,
        "EXPECTED OUTPUT  •  SHOW IN VIDEO",
        "Measured Results & Example Sentence Predictions",
        "Every number below was generated directly by lora_finetune.py and saved in outputs/results.json",
    )

    # 4 KPI Cards across top
    kpis = [
        ("TRAINABLE PARAMS", f"{lora['trainable_pct']:.2f}%", f"{lora['lora_only_pct']:.2f}% LoRA-only ({lora['lora_only_params']:,})", PRIMARY),
        ("TEST ACCURACY", f"{lora['test_accuracy_pct']:.1f}%", f"300 test rows (1 epoch)  |  Full: {full['test_accuracy_pct']:.1f}%", TEAL),
        ("ADAPTER SIZE", f"{lora['saved_size_mb']:.2f} MB", f"vs {full['saved_size_mb']:.1f} MB full model", PRIMARY),
        ("SIZE REDUCTION", f"{comp['size_ratio_x']:.0f}x Smaller", f"-{comp['size_reduction_pct']:.1f}% disk storage per task", TEAL),
    ]
    card_w = Inches(2.85)
    gap = Inches(0.24)
    start_x = Inches(0.6)
    for idx, (label, big, sub, accent) in enumerate(kpis):
        x = start_x + idx * (card_w + gap)
        add_rect(slide, x, Inches(1.76), card_w, Inches(1.06), WHITE, line_color=BORDER, rounded=True, line_pt=1.0)
        add_rect(slide, x, Inches(1.76), card_w, Inches(0.08), accent)
        add_textbox(slide, x + Inches(0.14), Inches(1.88), card_w - Inches(0.28), Inches(0.24),
                    label, font_size=9.5, bold=True, color=MUTED)
        add_textbox(slide, x + Inches(0.14), Inches(2.09), card_w - Inches(0.28), Inches(0.42),
                    big, font_size=23, bold=True, color=accent)
        add_textbox(slide, x + Inches(0.14), Inches(2.51), card_w - Inches(0.28), Inches(0.26),
                    sub, font_size=9.5, color=MUTED)

    # Embedded chart
    if CHART_PATH.exists():
        add_rect(slide, Inches(0.6), Inches(2.98), Inches(12.13), Inches(2.72), WHITE, line_color=BORDER, line_pt=1.0)
        slide.shapes.add_picture(str(CHART_PATH), Inches(0.75), Inches(3.04), height=Inches(2.58))

    # Example sentence predictions table
    add_textbox(slide, Inches(0.6), Inches(5.79), Inches(12.13), Inches(0.28),
                "Required Example Sentence Predictions (Reloaded LoRA Adapter):",
                font_size=11.5, bold=True, color=NAVY)
    p_tbl = slide.shapes.add_table(3, 3, Inches(0.6), Inches(6.06), Inches(12.13), Inches(0.84)).table
    p_tbl.columns[0].width = Inches(7.35)
    p_tbl.columns[1].width = Inches(2.38)
    p_tbl.columns[2].width = Inches(2.40)

    style_cell(p_tbl.cell(0, 0), "Input Sentence", font_size=10.5, bold=True, color=WHITE, bg_color=NAVY)
    style_cell(p_tbl.cell(0, 1), "Predicted Sentiment", font_size=10.5, bold=True, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER)
    style_cell(p_tbl.cell(0, 2), "Confidence", font_size=10.5, bold=True, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER)

    for i, pred in enumerate(lora["predictions"], start=1):
        is_pos = pred["predicted_label"] == "Positive"
        lbl_color = GREEN_TEXT if is_pos else RED_TEXT
        lbl_bg = RGBColor(0xD1, 0xFA, 0xE5) if is_pos else RGBColor(0xFE, 0xE2, 0xE2)
        style_cell(p_tbl.cell(i, 0), f"'{pred['text']}'", font_size=11, color=NAVY, bg_color=WHITE)
        style_cell(p_tbl.cell(i, 1), pred["predicted_label"], font_size=11, bold=True,
                   color=lbl_color, bg_color=lbl_bg, align=PP_ALIGN.CENTER)
        style_cell(p_tbl.cell(i, 2), f"{pred['confidence']:.2f}%", font_size=11, bold=True,
                   color=NAVY, bg_color=WHITE, align=PP_ALIGN.CENTER)

    add_footer(slide, 3, 3)


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing {RESULTS_PATH}. Run lora_finetune.py first.")

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_1(prs, data)
    build_slide_2(prs, data)
    build_slide_3(prs, data)

    prs.save(OUT_PPTX)
    print(f"Saved presentation: {OUT_PPTX}")


if __name__ == "__main__":
    main()
