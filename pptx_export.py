"""
pptx_export.py — 把当前生成结果自动排版成路演 PPT。

内容：
  1. 封面：靶点、Top1 关键指标
  2. Top 3 分子结构截图 + QED / SA / 结合能 / Reward
  3. ADMET 雷达图 + 结合能柱状图 + 明细表
  4. 结论与下一步

分母子截图由 RDKit Cairo 渲染为 PNG；雷达图/柱状图由 Pillow 绘制；
最终用 python-pptx 合成 16:9 的 .pptx。
"""

from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

from config import OUTPUTS_DIR, normalize_target
from molecule_utils import admet_profile

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------------
NAVY = RGBColor(18, 57, 91)
BLUE = RGBColor(37, 99, 235)
RED = RGBColor(220, 38, 38)
GREEN = RGBColor(5, 150, 105)
GRAY = RGBColor(90, 108, 125)
LIGHT = RGBColor(246, 248, 251)
BORDER = RGBColor(227, 232, 239)
WHITE = RGBColor(255, 255, 255)

PIL_COLORS: List[Tuple[int, int, int]] = [
    (37, 99, 235),
    (220, 38, 38),
    (5, 150, 105),
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """跨平台字体，雷达图内只用英文标签，避免中文缺字。"""
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 图片生成
# ---------------------------------------------------------------------------
def molecule_png(smiles: str, width: int = 900, height: int = 560) -> io.BytesIO:
    """把分子渲染成 PNG 字节流（RDKit Cairo 2D 结构图，可直接作为「分子截图」）。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        draw.text((30, height // 2), "Invalid SMILES", fill=(120, 120, 120), font=_font(28))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.minFontSize = 14
    options.maxFontSize = 30
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    buf = io.BytesIO(drawer.GetDrawingText())
    buf.seek(0)
    return buf


def radar_png(candidates: Sequence[Dict[str, object]], width: int = 1000, height: int = 760) -> io.BytesIO:
    """绘制 Top3 的 ADMET 五维雷达图（0~1，越大越优）。"""
    profiles = [admet_profile(str(c["smiles"])) for c in candidates[:3]]
    axes = list(profiles[0].keys()) if profiles else []
    n = len(axes)
    img = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    cx, cy, radius = width // 2, 350, 235
    f_small, f_label = _font(20), _font(24)

    def point(idx: int, value: float) -> Tuple[float, float]:
        angle = -math.pi / 2 + idx * 2 * math.pi / n
        return cx + radius * value * math.cos(angle), cy + radius * value * math.sin(angle)

    if n:
        # 同心网格
        for level in (0.2, 0.4, 0.6, 0.8, 1.0):
            poly = [point(i, level) for i in range(n)]
            od.line(poly + [poly[0]], fill=(210, 218, 226, 255), width=2)
        # 轴线 + 轴标签
        for i, axis in enumerate(axes):
            ex, ey = point(i, 1.0)
            od.line([(cx, cy), (ex, ey)], fill=(210, 218, 226, 255), width=2)
            lx, ly = point(i, 1.17)
            bbox = od.textbbox((0, 0), axis, font=f_label)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            od.text((lx - tw / 2, ly - th / 2), axis, fill=(55, 65, 81, 255), font=f_label)

        # 每个候选一个半透明多边形
        for idx, profile in enumerate(profiles):
            color = PIL_COLORS[idx % len(PIL_COLORS)]
            values = [profile[axis] for axis in axes]
            poly = [point(i, v) for i, v in enumerate(values)]
            od.polygon(poly, fill=(*color, 42))
            od.line(poly + [poly[0]], fill=(*color, 255), width=5)
            for px, py in poly:
                od.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(*color, 255))

    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)
    draw.text(
        (width // 2 - 250, 24),
        "ADMET Profile (0-1, higher is better)",
        fill=(30, 41, 59),
        font=_font(26),
    )

    # 图例
    legend_y = height - 92
    draw.line((70, legend_y + 14, 130, legend_y + 14), fill=PIL_COLORS[0], width=5)
    for i, candidate in enumerate(candidates[:3]):
        y = legend_y + i * 26
        if i:
            draw.line((70, y + 14, 130, y + 14), fill=PIL_COLORS[i % len(PIL_COLORS)], width=5)
        label = f"#{i+1}  {str(candidate['smiles'])[:42]}"
        draw.text((145, y), label, fill=(55, 65, 81), font=f_small)

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


def binding_png(candidates: Sequence[Dict[str, object]], width: int = 1000, height: int = 420) -> io.BytesIO:
    """绘制结合能横向对比柱状图（负值越低越好）。"""
    values = [float(c["binding_energy"]) for c in candidates[:3]]
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    f_title, f_label = _font(25), _font(22)

    draw.text(
        (40, 24),
        "Predicted Binding Energy (kcal/mol, lower is better)",
        fill=(30, 41, 59),
        font=f_title,
    )
    left, right = 80, width - 160
    top, row_h = 90, 86
    scale = max(10.0, max(abs(v) for v in values) * 1.15) if values else 10.0

    # 刻度线
    for tick in range(0, int(scale) + 1, 2):
        x = left + (right - left) * tick / scale
        draw.line((x, top - 8, x, top + row_h * 3), fill=(232, 236, 241), width=1)
        draw.text((x - 8, top + row_h * 3 + 8), str(tick), fill=(120, 130, 145), font=_font(16))

    for i, value in enumerate(values):
        y = top + i * row_h
        color = PIL_COLORS[i % len(PIL_COLORS)]
        bar_w = (right - left) * abs(value) / scale
        draw.rounded_rectangle((left, y + 12, left + max(bar_w, 4), y + 52), radius=8, fill=color)
        draw.text((28, y + 20), f"#{i+1}", fill=(55, 65, 81), font=f_label)
        draw.text(
            (left + max(bar_w, 4) + 12, y + 20),
            f"{value:.2f}",
            fill=color,
            font=f_label,
        )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# PPT 排版辅助
# ---------------------------------------------------------------------------
def _box(slide, left, top, width, height, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sp = slide.shapes.add_shape(shape, left, top, width, height)
    sp.fill.solid()
    sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(1)
    return sp


def _text(
    slide,
    text: str,
    left,
    top,
    width,
    height,
    *,
    size: int = 18,
    bold: bool = False,
    color: RGBColor = GRAY,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font_name: str = "Microsoft YaHei",
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = font_name
    return tb


def _header(slide, title: str, subtitle: str = "") -> None:
    _box(slide, Inches(0), Inches(0), Inches(13.333), Inches(0.16), NAVY, shape=MSO_SHAPE.RECTANGLE)
    _text(slide, title, Inches(0.55), Inches(0.34), Inches(12.2), Inches(0.55), size=30, bold=True, color=NAVY)
    if subtitle:
        _text(slide, subtitle, Inches(0.58), Inches(0.94), Inches(12.2), Inches(0.35), size=14, color=GRAY)


def _footer(slide, text: str) -> None:
    _text(
        slide,
        text,
        Inches(0.55),
        Inches(7.05),
        Inches(12.2),
        Inches(0.3),
        size=10,
        color=GRAY,
    )


def _fmt(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def build_pitch_deck(
    target: str,
    candidates: Sequence[Dict[str, object]],
    optimization_result: Optional[Dict[str, object]] = None,
    reward_history: Optional[Sequence[Dict[str, object]]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """生成路演 PPT，返回保存路径。"""
    if not candidates:
        raise ValueError("没有可导出的候选分子，请先运行生成流程。")

    target = normalize_target(target)
    top3 = list(candidates[:3])
    path = Path(output_path) if output_path else OUTPUTS_DIR / f"pitch_deck_{target}.pptx"
    path.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- Slide 1: 封面 ----
    slide = prs.slides.add_slide(blank)
    _box(slide, Inches(0), Inches(0), Inches(13.333), Inches(7.5), NAVY, shape=MSO_SHAPE.RECTANGLE)
    _box(slide, Inches(0.9), Inches(1.55), Inches(0.12), Inches(2.0), BLUE, shape=MSO_SHAPE.RECTANGLE)
    _text(slide, "AI 靶向分子生成与优化", Inches(1.25), Inches(1.5), Inches(11), Inches(0.85),
          size=40, bold=True, color=WHITE)
    _text(slide, "AI-Targeted Molecule Generator & Optimizer · 路演速览",
          Inches(1.28), Inches(2.45), Inches(11), Inches(0.45), size=18, color=RGBColor(191, 219, 254))
    _box(slide, Inches(1.25), Inches(3.25), Inches(2.5), Inches(0.6), BLUE)
    _text(slide, f"靶点  {target}", Inches(1.25), Inches(3.3), Inches(2.5), Inches(0.5),
          size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    kpis = [
        (f"Top1 Reward\n{_fmt(top3[0]['reward'])}", Inches(1.25)),
        (f"Top1 结合能\n{_fmt(top3[0]['binding_energy'], 2)} kcal/mol", Inches(5.1)),
        (f"候选分子\n{len(candidates)} 个", Inches(9.0)),
    ]
    for label, left in kpis:
        _box(slide, left, Inches(4.35), Inches(3.4), Inches(1.25), RGBColor(30, 64, 100))
        _text(slide, label, left + Inches(0.2), Inches(4.55), Inches(3.0), Inches(0.9),
              size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _text(slide, f"PPO + RDKit + 对接代理模型 · {datetime.now():%Y-%m-%d}",
          Inches(1.25), Inches(6.35), Inches(11), Inches(0.4), size=13, color=RGBColor(148, 174, 201))

    # ---- Slide 2: Top 3 分子截图 ----
    slide = prs.slides.add_slide(blank)
    _header(slide, "Top 3 候选分子", "结构截图由 RDKit 渲染 · 指标为代理模型与规则估计")
    card_w, card_h, gap = Inches(4.0), Inches(5.55), Inches(0.22)
    for i, cand in enumerate(top3):
        left = Inches(0.55) + i * (card_w + gap)
        top = Inches(1.45)
        _box(slide, left, top, card_w, card_h, WHITE, BORDER)
        _box(slide, left, top, card_w, Inches(0.46), RGBColor(*PIL_COLORS[i % 3]))
        _text(slide, f"#{i+1}  候选分子", left + Inches(0.2), top + Inches(0.04), Inches(3.6), Inches(0.38),
              size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
        slide.shapes.add_picture(molecule_png(str(cand["smiles"])), left + Inches(0.22), top + Inches(0.62),
                                 width=card_w - Inches(0.44))
        smi = str(cand["smiles"])
        short_smi = smi if len(smi) <= 46 else smi[:43] + "..."
        _text(slide, short_smi, left + Inches(0.22), top + Inches(3.02), Inches(3.58), Inches(0.8),
              size=11, color=GRAY, font_name="Consolas")
        metrics = [
            f"Reward     {_fmt(cand['reward'])}",
            f"QED        {_fmt(cand['qed'])}",
            f"SA         {_fmt(cand['sa_score'], 2)}",
            f"结合能     {_fmt(cand['binding_energy'], 2)} kcal/mol",
        ]
        _text(slide, "\n".join(metrics), left + Inches(0.24), top + Inches(3.88), Inches(3.55), Inches(1.5),
              size=14, color=NAVY)
    _footer(slide, "注：结合能来自轻量代理模型，非 AutoDock/湿实验实测值。")

    # ---- Slide 3: 雷达图 + 结合能 ----
    slide = prs.slides.add_slide(blank)
    _header(slide, "ADMET 画像与结合能对比", "Top 3 多维性质雷达图 · 结合能横向对比 · 明细数据")
    _box(slide, Inches(0.55), Inches(1.4), Inches(6.35), Inches(5.35), WHITE, BORDER)
    slide.shapes.add_picture(radar_png(top3), Inches(0.68), Inches(1.52), width=Inches(6.1))

    _box(slide, Inches(7.1), Inches(1.4), Inches(5.68), Inches(2.3), WHITE, BORDER)
    slide.shapes.add_picture(binding_png(top3), Inches(7.22), Inches(1.52), width=Inches(5.44))

    rows = len(top3) + 1
    table_shape = slide.shapes.add_table(rows, 4, Inches(7.1), Inches(3.95), Inches(5.68), Inches(2.5))
    table = table_shape.table
    for col, width in enumerate((Inches(0.7), Inches(2.5), Inches(1.35), Inches(1.13))):
        table.columns[col].width = width
    headers = ["排名", "SMILES", "结合能", "Reward"]
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r, cand in enumerate(top3, 1):
        smi = str(cand["smiles"])
        values = [f"#{r}", smi if len(smi) <= 30 else smi[:27] + "...",
                  _fmt(cand["binding_energy"], 2), _fmt(cand["reward"])]
        for c, val in enumerate(values):
            cell = table.cell(r, c)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10 if c == 1 else 11)
            p.font.color.rgb = NAVY
            if c == 1:
                p.font.name = "Consolas"
    _footer(slide, "ADMET 为规则画像；结合能越低（越负）表示预测亲和力越强。")

    # ---- Slide 4: 结论与下一步 ----
    slide = prs.slides.add_slide(blank)
    _header(slide, "结论与下一步", "从计算候选到实验验证的闭环建议")
    conclusions = [
        ("计算结论", f"Top1 分子 {str(top3[0]['smiles'])[:34]}，预测结合能 "
                    f"{_fmt(top3[0]['binding_energy'], 2)} kcal/mol，Reward {_fmt(top3[0]['reward'])}。"),
        ("训练表现", (
            f"PPO 平均 Reward {_fmt(reward_history[0]['mean_reward'], 3)} → "
            f"{_fmt(reward_history[-1]['mean_reward'], 3)}；"
            f"有效分子率 {_fmt(reward_history[0]['valid_ratio'], 2)} → "
            f"{_fmt(reward_history[-1]['valid_ratio'], 2)}。"
        ) if reward_history else "本次会话未触发重新训练，使用已保存的 PPO 权重。"),
        ("交互优化", (
            f"用户指令「{optimization_result.get('instruction')}」→ "
            f"`{optimization_result.get('optimized_smiles')}`。"
        ) if optimization_result else "本次会话未执行自然语言局部优化。"),
    ]
    for i, (title, body) in enumerate(conclusions):
        top = Inches(1.55) + i * Inches(1.55)
        _box(slide, Inches(0.55), top, Inches(12.23), Inches(1.32), WHITE, BORDER)
        _box(slide, Inches(0.55), top, Inches(0.12), Inches(1.32), RGBColor(*PIL_COLORS[i % 3]),
             shape=MSO_SHAPE.RECTANGLE)
        _text(slide, title, Inches(0.9), top + Inches(0.16), Inches(2.0), Inches(0.4),
              size=17, bold=True, color=NAVY)
        _text(slide, body, Inches(2.9), top + Inches(0.16), Inches(9.6), Inches(1.0),
              size=15, color=GRAY)
    _box(slide, Inches(0.55), Inches(6.25), Inches(12.23), Inches(0.6), RGBColor(235, 245, 255))
    _text(slide, "下一步：湿实验验证 Top 3 分子；用 PDBbind / BindingDB 真实标签微调代理模型。",
          Inches(0.8), Inches(6.35), Inches(11.8), Inches(0.4), size=14, bold=True, color=NAVY)
    _footer(slide, "本 PPT 由 AI-Targeted Molecule Generator & Optimizer 自动生成，仅供科研探索。")

    prs.save(str(path))
    return path


if __name__ == "__main__":
    demo = [
        {"smiles": "O=C(O)c1ccccc1", "qed": 0.86, "sa_score": 1.2,
         "binding_energy": -7.96, "reward": 2.1},
        {"smiles": "Cc1ccccc1", "qed": 0.71, "sa_score": 1.1,
         "binding_energy": -5.2, "reward": 1.4},
        {"smiles": "CCO", "qed": 0.44, "sa_score": 1.0,
         "binding_energy": -3.1, "reward": 0.8},
    ]
    print("saved:", build_pitch_deck("EGFR", demo))
