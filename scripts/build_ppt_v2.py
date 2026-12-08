"""Build the 28-slide PPT for assignment 3 (Chinese), embedding all 8 demo videos.

Output: `report_v2/作业三_PPT_2452628_倪绍鑫.pptx`. Formulas are rendered as images with matplotlib mathtext.
"""


import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures_v2")
VID_DIR = os.path.join(ROOT, "videos_v2")
REP_DIR = os.path.join(ROOT, "report_v2")
os.makedirs(REP_DIR, exist_ok=True)

import imageio.v2 as imageio
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Theme colors
NAVY = RGBColor(15, 41, 66)        # #0F2942
TEAL = RGBColor(0, 137, 123)       # #00897B
BLUE = RGBColor(0, 114, 178)       # #0072B2
AMBER = RGBColor(230, 159, 0)      # #E69F00
RED = RGBColor(213, 94, 0)         # #D55E00
DARK = RGBColor(30, 38, 46)        # #1E262E
MUTED = RGBColor(92, 107, 122)     # #5C6B7A
LIGHT_BG = RGBColor(244, 247, 250) # #F4F7FA
CODE_BG = RGBColor(241, 245, 249)  # #F1F5F9
WHITE = RGBColor(255, 255, 255)
BORDER = RGBColor(210, 220, 230)

FONT_CN = "Microsoft YaHei"
FONT_EN = "Arial"
FONT_MONO = "Consolas"


def extract_poster(mp4_path: str, out_png: str, frame_idx: int = 10) -> str:
    reader = imageio.get_reader(mp4_path)
    n = reader.count_frames()
    idx = min(frame_idx, max(0, n - 1))
    frame = reader.get_data(idx)
    reader.close()
    imageio.imwrite(out_png, frame)
    return out_png


def set_slide_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, tag: str, page_num: int, total_pages: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(0.24), Inches(2.20), Inches(0.32))
    pill.adjustments[0] = 0.25
    pill.fill.solid(); pill.fill.fore_color.rgb = NAVY; pill.line.fill.background()
    tf = pill.text_frame; tf.word_wrap = False; tf.margin_left = tf.margin_right = Pt(4); tf.margin_top = tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = tag; r.font.name = FONT_CN; r.font.size = Pt(10.5); r.font.bold = True; r.font.color.rgb = WHITE

    tb = slide.shapes.add_textbox(Inches(2.80), Inches(0.18), Inches(10.05), Inches(0.55))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_top = Pt(2)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.name = FONT_CN; r.font.size = Pt(18.5); r.font.bold = True; r.font.color.rgb = NAVY

    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.84), Inches(12.43), Inches(0.02))
    ln.fill.solid(); ln.fill.fore_color.rgb = BORDER; ln.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.14), Inches(10.5), Inches(0.28))
    p = ft.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "同济大学《机器人智能控制》个人作业 3 · 面向异质交互交通的风险感知潜在世界模型高速换道决策研究"
    r.font.name = FONT_CN; r.font.size = Pt(9.5); r.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.6), Inches(7.14), Inches(1.28), Inches(0.28))
    p = pg.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = f"{page_num} / {total_pages}"
    r.font.name = FONT_EN; r.font.size = Pt(10); r.font.bold = True; r.font.color.rgb = NAVY

    # Thin progress bar along the bottom edge (shows where we are in the talk)
    track = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.44), Inches(13.333), Inches(0.06))
    track.fill.solid(); track.fill.fore_color.rgb = RGBColor(226, 233, 240); track.line.fill.background()
    done = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.44), Inches(13.333 * page_num / total_pages), Inches(0.06))
    done.fill.solid(); done.fill.fore_color.rgb = TEAL; done.line.fill.background()


def _text_units(s: str) -> float:
    """Approximate rendered width of a string in 'em' units (CJK/full-width = 1, ASCII ~= 0.55)."""
    return sum(1.0 if ord(ch) > 0x2E7F else 0.55 for ch in s)


def _fit_body_pt(lines: list[str], w: float, h: float, base_pt: float, title_pt: float, max_pt: float) -> float:
    """Largest body size in [base_pt, max_pt] whose estimated wrapped height fits the card (conservative)."""
    usable_w = (w - 0.28 - 0.12) * 0.94
    usable_h = (h - 0.16) * 0.93 - (title_pt * 1.30 + 5.0) / 72.0
    best = base_pt
    pt = base_pt
    while pt <= max_pt + 1e-6:
        cpl = usable_w * 72.0 / pt
        need = 0.0
        for ln in lines:
            n_lines = max(1, int(-(-_text_units(ln) // cpl)))
            need += n_lines * pt * 1.32 / 72.0 + 4.0 / 72.0
        if need <= usable_h:
            best = pt
        pt += 0.25
    return round(best, 2)


def _add_rich_line(p, line: str, accent: RGBColor, pt: float):
    """Render one card line: coloured bullet / number marker + bold lead phrase before the first '：'."""
    body = line
    indent = ""
    if body.startswith("  "):
        indent = "    "
        body = body.lstrip()
    marker = None
    if body.startswith("• "):
        marker, body = "●", body[2:]
    elif body.startswith("- "):
        marker, body = "–", body[2:]
    else:
        m = re.match(r"^(\d+)\.\s+", body)
        if m:
            marker, body = m.group(1) + ".", body[m.end():]
    if indent:
        r = p.add_run(); r.text = indent; r.font.size = Pt(pt)
    if marker:
        r = p.add_run(); r.text = marker + " "
        r.font.name = FONT_EN; r.font.bold = True; r.font.color.rgb = accent
        r.font.size = Pt(pt * (0.62 if marker == "●" else 1.0))
    lead, rest = "", body
    k = body.find("：")
    if 0 < k <= 22 and "；" not in body[:k]:
        lead, rest = body[: k + 1], body[k + 1:]
    if lead:
        r = p.add_run(); r.text = lead
        r.font.name = FONT_CN; r.font.size = Pt(pt); r.font.bold = True; r.font.color.rgb = NAVY
    r = p.add_run(); r.text = rest
    r.font.name = FONT_CN; r.font.size = Pt(pt); r.font.color.rgb = DARK


def add_card(
    slide, x, y, w, h, title: str, lines: list[str],
    accent: RGBColor = TEAL, bg: RGBColor = LIGHT_BG,
    body_pt: float = 12.0, title_pt: float = 13.0, mono: bool = False, autofit: bool = True,
):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.035
    box.fill.solid(); box.fill.fore_color.rgb = bg
    box.line.color.rgb = BORDER; box.line.width = Pt(1.0)

    st = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.08), Inches(0.08), Inches(h - 0.16))
    st.fill.solid(); st.fill.fore_color.rgb = accent; st.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.08), Inches(w - 0.28), Inches(h - 0.14))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_right = Pt(4); tf.margin_top = Pt(2)
    p0 = tf.paragraphs[0]; p0.space_after = Pt(5)
    r0 = p0.add_run(); r0.text = title; r0.font.name = FONT_CN; r0.font.size = Pt(title_pt); r0.font.bold = True; r0.font.color.rgb = accent

    pt = body_pt
    if autofit and not mono:
        pt = _fit_body_pt(lines, w, h, body_pt, title_pt, max_pt=min(16.0, body_pt + 4.0))
    for line in lines:
        p = tf.add_paragraph(); p.space_after = Pt(4 if not mono else 1.5)
        if mono:
            r = p.add_run(); r.text = line
            r.font.name = FONT_MONO; r.font.size = Pt(pt); r.font.color.rgb = DARK
        else:
            _add_rich_line(p, line, accent, pt)


def add_picture_fit(slide, img_path: str, x, y, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    dx = (max_w - w) / 2.0
    dy = (max_h - h) / 2.0
    return slide.shapes.add_picture(img_path, Inches(x + dx), Inches(y + dy), width=Inches(w), height=Inches(h))


def add_styled_table(
    slide, x, y, w, h, headers: list[str], rows: list[list[str]],
    col_widths: list[float] | None = None, highlight_rows: set[int] | None = None,
    font_pt: float = 11.0,
):
    n_r = len(rows) + 1
    n_c = len(headers)
    shape = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_i, htxt in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = htxt; r.font.name = FONT_CN; r.font.size = Pt(font_pt); r.font.bold = True; r.font.color.rgb = WHITE

    for r_i, row in enumerate(rows):
        is_hl = highlight_rows and (r_i in highlight_rows)
        row_bg = RGBColor(224, 242, 241) if is_hl else (WHITE if r_i % 2 == 0 else LIGHT_BG)
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i + 1, c_i)
            cell.fill.solid(); cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val; r.font.name = FONT_CN; r.font.size = Pt(font_pt)
            r.font.bold = bool(is_hl or c_i == 0)
            r.font.color.rgb = NAVY if is_hl else DARK
    return shape



MATH_DIR = os.path.join(REP_DIR, "_math_ppt")


def render_formula(latex: str, fontsize: float = 22) -> str:
    """Render a LaTeX formula to PNG with matplotlib mathtext (Computer Modern), cached by hash."""
    import hashlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(MATH_DIR, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    path = os.path.join(MATH_DIR, hashlib.md5(f"{latex}|{fontsize}".encode("utf-8")).hexdigest()[:12] + ".png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=fontsize, color="#0F2942")
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


def add_formula(slide, latex: str, x, y, max_w, max_h, fontsize: float = 22):
    return add_picture_fit(slide, render_formula(latex, fontsize), x, y, max_w, max_h)


def add_video(slide, mp4: str, x, y, max_w, max_h, poster_idx: int):
    reader = imageio.get_reader(mp4)
    fr = reader.get_data(min(poster_idx, reader.count_frames() - 1))
    reader.close()
    vh, vw = fr.shape[:2]
    poster = os.path.join(REP_DIR, "_poster_" + os.path.basename(mp4).replace(".mp4", ".png"))
    imageio.imwrite(poster, fr)
    ratio = min(max_w / vw, max_h / vh)
    w, h = vw * ratio, vh * ratio
    slide.shapes.add_movie(mp4, Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), width=Inches(w), height=Inches(h),
                           poster_frame_image=poster, mime_type="video/mp4")
    return poster


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 28
    PAGE = [1]
    posters: list[str] = []

    def new_slide(title: str, tag: str):
        PAGE[0] += 1
        s = prs.slides.add_slide(blank)
        set_slide_bg(s, WHITE)
        add_header(s, title, f"{PAGE[0] - 1:02d} {tag}", PAGE[0], TOTAL)
        return s

    # ==================== COVER ====================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)
    st1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    st1.fill.solid(); st1.fill.fore_color.rgb = TEAL; st1.line.fill.background()
    st2 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(4.52), Inches(3.4), Inches(0.06))
    st2.fill.solid(); st2.fill.fore_color.rgb = TEAL; st2.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.10), Inches(11.6), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "同济大学《机器人智能控制》· 篇章三：强化学习项目实践（个人作业 3）"
    r.font.name = FONT_CN; r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = RGBColor(128, 203, 196)

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.78), Inches(11.6), Inches(1.8))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.space_after = Pt(12)
    r = p.add_run(); r.text = "面向异质交互交通的风险感知潜在世界模型\n高速换道决策研究"
    r.font.name = FONT_CN; r.font.size = Pt(34); r.font.bold = True; r.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = "先在“想象”中试错，再在现实中安全行动"
    r2.font.name = FONT_CN; r2.font.size = Pt(17); r2.font.color.rgb = RGBColor(186, 204, 220)

    meta_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(4.88), Inches(11.5), Inches(1.78))
    meta_box.adjustments[0] = 0.04
    meta_box.fill.solid(); meta_box.fill.fore_color.rgb = RGBColor(23, 56, 88); meta_box.line.color.rgb = TEAL
    mtf = meta_box.text_frame; mtf.word_wrap = True; mtf.margin_left = Inches(0.28); mtf.margin_top = Inches(0.18)
    road = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.6), Inches(0.34), Inches(4.35), Inches(0.62))
    road.fill.solid(); road.fill.fore_color.rgb = RGBColor(23, 56, 88); road.line.fill.background()
    for ly in (0.34, 0.96):
        edge = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.6), Inches(ly - 0.012), Inches(4.35), Inches(0.024))
        edge.fill.solid(); edge.fill.fore_color.rgb = AMBER; edge.line.fill.background()
    for ly in (0.547, 0.753):
        for k in range(9):
            dash = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.7 + k * 0.48), Inches(ly - 0.008), Inches(0.24), Inches(0.016))
            dash.fill.solid(); dash.fill.fore_color.rgb = RGBColor(160, 180, 200); dash.line.fill.background()
    for cx, lane, col in [(9.0, 0, RGBColor(67, 160, 71)), (10.35, 2, RGBColor(229, 57, 53)), (11.25, 0, RGBColor(30, 136, 229)),
                          (12.2, 1, RGBColor(67, 160, 71)), (9.75, 1, RGBColor(0, 229, 255))]:
        car = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(0.383 + lane * 0.206), Inches(0.36), Inches(0.12))
        car.fill.solid(); car.fill.fore_color.rgb = col
        car.line.color.rgb = WHITE; car.line.width = Pt(0.75)

    for idx_m, ln_txt in enumerate([
        "汇报人：倪绍鑫　　学号：2452628　　日期：2026 年 12 月",
        "关键词：潜在世界模型 · 约束强化学习 · 部分可观测 · PID-Lagrangian · 想象时域",
        "核心思路：先学会预测“世界会怎样变化”，在想象中反复试错；把安全写成约束，而不是一个固定惩罚",
    ]):
        pm = mtf.paragraphs[0] if idx_m == 0 else mtf.add_paragraph()
        pm.alignment = PP_ALIGN.LEFT; pm.space_after = Pt(7)
        rm = pm.add_run(); rm.text = ln_txt; rm.font.name = FONT_CN; rm.font.size = Pt(13.5); rm.font.color.rgb = WHITE

    # ==================== PROBLEM & RQ ====================
    s2 = new_slide("高速交互换道面临试错代价、风格不可见与安全约束三重挑战", "问题与 RQ")
    add_card(s2, 0.45, 1.05, 5.85, 2.78, "选题的由来：课程学习中的感悟", [
        "• 学习无模型方法时，我感到它们都依赖大量真实试错；换成真实的车，每次试错都可能是事故，能否先在“脑中”试错？",
        "• 学习基于模型的强化学习时，我被“先学模型再规划”启发，也开始想：模型不准时会怎样？想得越远越好吗？",
        "• 学习分层控制时，我意识到强化学习只需做“何时换道、要不要减速”的高层决策，底层交给控制器。",
    ], accent=NAVY, body_pt=12.0)
    add_card(s2, 0.45, 4.02, 5.85, 2.90, "三大难点与对应思路", [
        "1. 真实碰撞代价高 → 学一个世界模型，在想象中试错；",
        "2. 他车风格看不见（礼让 vs 阻挡）→ 持久跟踪每辆车 + 注意力 + 循环记忆，从交互历史中推断；",
        "3. 策略会钻模型的空子 → 物理先验约束模型、安全写成约束、再用解析护盾兜底。",
    ], accent=TEAL, body_pt=12.0)
    add_card(s2, 6.55, 1.05, 6.33, 5.87, "五个核心研究问题（RQ1–RQ5）", [
        "• RQ1（样本效率与训练风险）：150k 步内，世界模型能否以更少的训练期碰撞获得更好的安全-效率权衡？无模型方法续训到 500k 步后如何？",
        "• RQ2（约束在两类框架中的效果）：相同预算 d = 0.040 下，PID-Lagrangian 在有模型和无模型方法中是否都有效？为什么？",
        "• RQ3（意图推断）：RSSM 的隐状态是否编码了看不见的他车风格？",
        "• RQ4（想象时域）：模型比恒速外推更准之后，闭环表现随 H ∈ {3, 5, 10, 15, 25} 如何变化？",
        "• RQ5（安全来自哪里）：解析 TTC 护盾与单模型想象拦截各贡献了多少安全？",
    ], accent=BLUE, body_pt=12.6)

    # ==================== RELATED WORK ====================
    s3 = new_slide("区分前人方法、开源依赖与本项目自主实现的部分", "文献与分工")
    add_styled_table(
        s3, 0.45, 1.05, 12.43, 2.95,
        ["前人代表工作", "借鉴的核心思想", "本项目的整合与改动"],
        [
            ["Social Attention (2019)", "用自注意力建模车与车之间的关系", "加入 8 个持久跟踪槽位，让循环模型能跨步追踪同一辆车；消融对比 MLP 编码器"],
            ["DreamerV3 (2023)", "离散隐变量 RSSM、在潜空间想象", "提出物理锚定残差头：下一帧 = 恒速外推 + 学到的修正"],
            ["SafeDreamer / PID-Lag", "想象中的拉格朗日约束、PID 调节乘子", "配合稠密 TTC 代价与风险偏置回放；无模型基线使用相同预算的 PID-Lagrangian"],
            ["模型护盾 (2023)", "用世界模型前瞻过滤危险动作", "与解析 TTC 护盾、“一直保持车道”策略并列评测，检验其可靠性"],
        ],
        col_widths=[2.45, 3.85, 6.13], font_pt=11.0,
    )
    add_styled_table(
        s3, 0.45, 4.18, 12.43, 2.75,
        ["系统模块", "复用的开源框架", "本项目自主实现（src/ 与 scripts/）"],
        [
            ["仿真与异质交互", "Gymnasium / highway-env", "三阶段异质交互他车（礼让/阻挡/急刹）、持久槽位、稠密代价与碰撞责任归因"],
            ["世界模型与约束 RL", "PyTorch", "实体注意力编码器、离散 RSSM、残差动力学头、双 Critic、PID-Lagrangian、专家预热"],
            ["无模型与规则基线", "Stable-Baselines3 / sb3-contrib", "PID-Lagrangian 奖励-代价包装；三档 IDM+MOBIL 规则与 TTC 护盾"],
            ["评测与可视化", "NumPy / SciPy / Matplotlib", "置信区间与多重比较校正统计、11 张分析图与 8 段演示视频渲染"],
        ],
        col_widths=[2.15, 3.65, 6.63], highlight_rows={0, 1}, font_pt=10.8,
    )

    # ==================== V1 LESSONS ====================
    s4 = new_slide("第一版实验的教训：先确认问题本身定义对了，再比较算法", "v1 的教训")
    add_card(s4, 0.45, 1.05, 6.05, 3.05, "第一版（v1）暴露的 4 个问题", [
        "1. 环境不真实：激进车在自车已经切入后仍全力加速撞上来，且不区分谁的责任；",
        "2. 对照不对称：带约束的方法去比不带约束的 PPO；6 个槽位没有驱逐规则，近车看不见；",
        "3. 训练太短：25k 步 × 3 个种子，PPO 类方法远未收敛；",
        "4. 没和最简单的基线比：世界模型从未与“所有车匀速直行”的恒速外推比较。",
    ], accent=RED, body_pt=11.8)
    add_card(s4, 6.80, 1.05, 6.08, 3.05, "从中学到的", [
        "• 强化学习会忠实地利用环境里的每一个漏洞，环境错了，所有比较都失去意义；",
        "• 要回答“约束有没有用”，就必须让有/无约束、有/无模型两两对照；",
        "• 一个模型“好不好”，要先和最朴素的物理基线比；",
        "• 于是 v2 先修环境、再做两项基础检验，最后才开展完整对比。",
    ], accent=TEAL, body_pt=11.8)
    add_styled_table(
        s4, 0.45, 4.30, 12.43, 2.62,
        ["基础检验", "要回答的问题", "结果"],
        [
            ["环境检验", "他车风格是否真的影响决策？", "切入保守车前方 15 种情形全为 0% 碰撞；按风格调整间隙的策略在 22.49 m/s 下 0% 碰撞，不看风格的策略同速下 4.0%"],
            ["难度标定", "环境不能太简单也不能太难", "同观测规则基线碰撞率 9.0%，据此设定安全预算 d = 1.5 × 0.0266 ≈ 0.040"],
            ["世界模型检验", "模型能否比恒速外推更准？", "单步误差 0.266 m vs 恒速外推 0.691 m（低 61.5%）；直接解码（v1 做法）高达 11.9 m"],
        ],
        col_widths=[1.85, 3.35, 7.23], highlight_rows={0, 2}, font_pt=11.0,
    )

    # ==================== CMDP MODELING ====================
    s5 = new_slide("把换道问题建模为约束部分可观测马尔可夫决策过程", "问题建模")
    add_card(s5, 0.45, 1.05, 6.10, 2.15, "约束 POMDP：M = (S, O, A, P, R, C, γ, d)", [
        "• 隐状态：28 辆他车的运动学 + 看不见的风格（保守 35% / 普通 25% / 激进 40%）；",
        "• 观测：9×10 实体矩阵（自车 + 8 个持久跟踪槽位）；",
        "• 每 0.5 s 决策一次，仿真 10 Hz，单回合最长 30 s，γ = 0.99。",
    ], accent=NAVY, body_pt=11.6)
    add_card(s5, 6.78, 1.05, 6.10, 2.15, "动作、奖励与安全代价", [
        "• 动作：左变道 / 保持 / 右变道 / 加速 / 减速，底层控制器跟踪执行；",
        "• 奖励：速度收益 + 存活奖励 − 轻微变道惩罚，碰撞 −10；",
        "• 代价：由 TTC 与净距算出的 [0, 1] 连续风险，碰撞为 1；碰撞再区分自车全责与被追尾。",
    ], accent=TEAL, body_pt=11.6)
    band = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(3.34), Inches(12.43), Inches(1.30))
    band.adjustments[0] = 0.06
    band.fill.solid(); band.fill.fore_color.rgb = LIGHT_BG; band.line.color.rgb = BORDER
    tb = s5.shapes.add_textbox(Inches(0.62), Inches(3.40), Inches(2.6), Inches(1.2))
    tf = tb.text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run(); r.text = "优化目标"; r.font.name = FONT_CN; r.font.size = Pt(13); r.font.bold = True; r.font.color.rgb = NAVY
    p = tf.add_paragraph(); r = p.add_run(); r.text = "安全被写成约束，它的“价格” λ 由学习过程自己决定"
    r.font.name = FONT_CN; r.font.size = Pt(11); r.font.color.rgb = DARK
    add_formula(s5, r"\max_{\pi}\; \mathbb{E}_{\pi}\left[\sum_{t=0}^{T-1} \gamma^t R(s_t, a_t)\right] \quad \mathrm{s.t.} \quad \mathbb{E}_{\pi}\left[\dfrac{1}{T}\sum_{t=0}^{T-1} C(s_t, a_t)\right] \leq d = 0.040",
                3.30, 3.42, 9.45, 1.14)
    add_styled_table(
        s5, 0.45, 4.80, 12.43, 2.15,
        ["观测槽位（9 × 10）", "维 0", "维 1–2", "维 3–4", "维 5–6", "维 7–8", "维 9"],
        [
            ["槽 0（自车）", "存在 = 1", "0, 0", "纵/横向速度", "车道号、目标车道偏移", "车速、正在变道", "距上次变道时长"],
            ["槽 1–8（他车）", "存在 {0,1}", "相对纵/横距", "相对纵/横速", "相对车道、航向", "估计纵向加速度、变道标志", "已跟踪时长"],
            ["Oracle 对照", "同上", "同上", "同上", "同上", "同上", "另附 3 维真实风格（9×13）"],
        ],
        col_widths=[2.35, 1.25, 1.65, 1.65, 2.05, 2.25, 1.23], highlight_rows={1}, font_pt=10.4,
    )

    # ==================== ENV & VOI ====================
    s6 = new_slide("他车风格确实影响决策：知道风格的策略又快又安全", "环境检验")
    add_picture_fit(s6, os.path.join(FIG_DIR, "fig02_gate_g1_voi_v2.png"), 0.40, 1.00, 12.50, 4.55)
    add_card(s6, 0.45, 5.65, 3.95, 1.32, "环境物理可信（左图）", [
        "• 切入保守车前方：15 种情形均 0% 碰撞；",
        "• 激进车在 16 m 以上都能刹住，不再“自杀式撞击”。",
    ], accent=BLUE, body_pt=11.5)
    add_card(s6, 4.68, 5.65, 4.05, 1.32, "知道风格的价值（右图）", [
        "• 按风格调整间隙：22.49 m/s 下 0% 碰撞；",
        "• 不看风格：同样车速下碰撞率 4.0%。",
    ], accent=TEAL, body_pt=11.5)
    add_card(s6, 9.00, 5.65, 3.88, 1.32, "难度标定与安全预算", [
        "• 同观测规则基线碰撞率 9.0%；",
        "• 安全预算 d = 1.5 × 0.0266 ≈ 0.040。",
    ], accent=NAVY, body_pt=11.5)

    # ==================== WM DIAGNOSIS ====================
    s7 = new_slide("不让网络从零学物理：残差世界模型比恒速外推准 61.5%", "世界模型检验")
    add_picture_fit(s7, os.path.join(FIG_DIR, "fig_gate_g3_wm_diag.png"), 0.40, 1.00, 12.50, 4.52)
    add_card(s7, 0.45, 5.62, 4.00, 1.35, "一开始的问题", [
        "• 直接预测坐标的解码器误差 1.56 m，甚至不如恒速外推（1.53 m）；",
        "• 原因：归一化坐标的误差太小，梯度被淹没。",
    ], accent=RED, body_pt=11.2)
    add_card(s7, 4.68, 5.62, 4.00, 1.35, "改进思路", [
        "• 下一帧 = 恒速外推 + 网络学到的修正，误差以米为单位计算；",
        "• 排除刚换车、位置会“瞬移”的槽位。",
    ], accent=TEAL, body_pt=11.2)
    add_card(s7, 8.91, 5.62, 3.97, 1.35, "改进后的效果", [
        "• 单步误差 0.266 m vs 恒速外推 0.691 m；",
        "• 训练完成后 0.236 m vs 0.752 m，代价头 AUROC 0.978。",
    ], accent=BLUE, body_pt=11.2)

    # ==================== ARCHITECTURE ====================
    s8 = new_slide("整体框架：实体注意力 + 残差世界模型 + 双 Critic 约束想象（2.80M 参数）", "系统架构")
    add_picture_fit(s8, os.path.join(FIG_DIR, "fig01_architecture_v2.png"), 0.35, 0.96, 8.55, 5.95)
    add_styled_table(
        s8, 9.02, 1.02, 3.86, 3.98,
        ["子模块", "参数量", "占比"],
        [
            ["实体注意力编码器", "287,168", "10.3%"],
            ["离散 RSSM（16×16）", "792,576", "28.3%"],
            ["观测解码器", "221,274", "7.9%"],
            ["残差动力学头", "307,657", "11.0%"],
            ["奖励头 + 继续头", "396,802", "14.2%"],
            ["代价头", "198,401", "7.1%"],
            ["策略网络（5 动作）", "199,429", "7.1%"],
            ["奖励/代价双 Critic", "396,802", "14.2%"],
            ["合计", "2,800,109", "100%"],
        ],
        col_widths=[2.12, 0.98, 0.76], highlight_rows={3, 8}, font_pt=9.6,
    )
    add_card(s8, 9.02, 5.14, 3.86, 1.82, "三个关键设计", [
        "• 物理先验：只学偏离匀速的部分；",
        "• 让稀有危险样本被看见：35% 风险采样 + 加权；",
        "• 双 Critic：奖励与代价分开估计。",
    ], accent=TEAL, body_pt=11.0, title_pt=12.0)

    # ==================== ALGORITHM & FORMULAS ====================
    s9 = new_slide("算法流程：先学世界模型，再在想象中做约束优化", "算法与公式")
    add_card(s9, 0.45, 1.05, 6.45, 5.90, "算法 1：Safe-Interactive Dreamer 主循环", [
        "1. 编码器 + RSSM 把最新观测压缩为潜状态 s = (h, z)；",
        "2. 策略网络选择动作，在真实环境执行，得到奖励 r 与代价 c；",
        "3. 存入序列回放池，并标记高风险 / 碰撞片段；",
        "4. 每 4 个交互步训练一次：",
        "  - 按“35% 高风险 + 65% 均匀”采样长度 24 的序列；",
        "  - 更新世界模型：重构、残差动力学、奖励、代价（分级加权）与 KL 损失；",
        "  - 固定世界模型，从后验状态出发在潜空间想象 H 步；",
        "  - 两个 Critic 分别估计奖励与代价的 λ-回报和优势 A_R、A_C；",
        "  - 用 PID 控制器根据“想象代价 − 预算 d”更新乘子 λ；",
        "  - 用组合优势更新策略，并分别更新两个 Critic。",
        "5. 重复直到 150k 真实交互步。",
    ], accent=NAVY, bg=CODE_BG, body_pt=12.0, title_pt=12.5)
    add_card(s9, 7.12, 1.05, 5.76, 1.85, "1. 物理锚定残差：只学偏离匀速的部分", [
        "• CV 为恒速外推，Δ 为网络预测的修正量。",
    ], accent=TEAL, body_pt=11.2, title_pt=12.5, autofit=False)
    add_formula(s9, r"\hat{o}_t = \mathrm{CV}(o_{t-1}) + \Delta_\phi(s^{\mathrm{prior}}_t,\, o_{t-1})", 7.40, 1.95, 5.30, 0.85)
    add_card(s9, 7.12, 3.06, 5.76, 1.85, "2. 双 Critic 组合优势：λ 只在最后出现", [
        "• 奖励与代价的价值分开学，各自目标平稳。",
    ], accent=AMBER, body_pt=11.2, title_pt=12.5, autofit=False)
    add_formula(s9, r"A^{\mathrm{total}}_k = \dfrac{A^R_k - \lambda A^C_k}{1 + 0.35\lambda}", 7.40, 3.88, 5.30, 0.98)
    add_card(s9, 7.12, 5.07, 5.76, 1.88, "3. PID 调节 λ：一个以代价为被控量的反馈回路", [
        "• Δc = 想象平均代价 − 预算 d；超预算越多、越久，λ 越大。",
    ], accent=BLUE, body_pt=11.2, title_pt=12.5, autofit=False)
    add_formula(s9, r"\lambda \leftarrow \mathrm{clip}\left(K_p\,\Delta_c^{+} + K_i\,I_c + K_d\,\dot{\Delta}_c^{+},\ 0,\ \lambda_{\max}\right)", 7.40, 5.92, 5.30, 0.92)

    # ==================== EXPERIMENT SETUP ====================
    s10 = new_slide("实验设计：相同预算下的有/无模型 × 有/无约束对照", "实验设置")
    add_card(s10, 0.45, 1.05, 6.05, 2.85, "对比方法", [
        "• 本文方法；去掉约束的同一世界模型（Dreamer，λ = 0）；能看到真实风格的 Oracle 版本；",
        "• 无模型：PPO、RecurrentPPO（LSTM 记忆）及各自的 PID-Lagrangian 版本、DQN；",
        "• 规则：IDM+MOBIL（全局特权 / 同观测 / Oracle 三档）。",
    ], accent=NAVY, body_pt=11.8)
    add_card(s10, 6.78, 1.05, 6.10, 2.85, "训练与评测方式", [
        "• 每个学习方法训练 150k 真实交互步、5 个种子；PPO-Lag 与 RecurrentPPO-Lag 续训到 500k 作参考；",
        "• 所有方法在同样的 100 个测试场景上评测（共 500 回合/方法）；",
        "• 报告均值与 95% 置信区间，两两比较做多重比较校正。",
    ], accent=TEAL, body_pt=11.8)
    add_styled_table(
        s10, 0.45, 4.12, 12.43, 2.80,
        ["实验", "内容", "对应问题"],
        [
            ["E1", "主对比：8 个学习方法 + 3 个规则基线；无模型约束方法续训到 500k", "RQ1、RQ2"],
            ["E2", "线性风格探针、观察时长曲线、闭环换道行为", "RQ3"],
            ["E3 / E4", "6 组组件消融；想象时域 H ∈ {3, 5, 10, 15, 25} 与开环误差", "各组件作用、RQ4"],
            ["E5 / E6 / E7", "激进车比例 / 噪声 / 急刹等分布外测试；安全护盾归因；5k 专家预热 vs 纯模仿", "泛化、RQ5"],
        ],
        col_widths=[1.8, 8.3, 2.33], font_pt=11.6,
    )

    # ==================== E1 MAIN ====================
    s11 = new_slide("世界模型 + 约束：碰撞率显著降低 16.0 个百分点，且唯一满足安全预算", "主实验 E1")
    add_picture_fit(s11, os.path.join(FIG_DIR, "fig03_e1_main_2x2_v2.png"), 0.35, 0.96, 12.63, 4.05)
    add_styled_table(
        s11, 0.45, 5.06, 12.43, 1.96,
        ["关键比较（150k 步，5 种子）", "指标", "差值 [95% CI]", "校正后 p", "结论"],
        [
            ["本文 vs 无约束 Dreamer", "全责碰撞率 / 回报", "-16.0% [-22.4, -9.0]  /  +8.71", "0.033 / 0.018", "均显著"],
            ["本文 vs RecurrentPPO-Lag", "训练累计碰撞 / 全责碰撞率", "-1,592 [-1,710, -1,463]  /  -26.2%", "<0.0001 / 0.063", "累计碰撞显著"],
            ["PPO-Lag vs PPO；RecPPO-Lag vs RecPPO", "全责碰撞率", "+2.6% [-5.0, +10.0]  /  -2.4%", "1.000 / 1.000", "约束在无模型中无效"],
        ],
        col_widths=[3.65, 2.45, 3.25, 1.55, 1.53], highlight_rows={0}, font_pt=10.8,
    )

    # ==================== E1 CURVES ====================
    s12 = new_slide("把试错搬进想象：无模型方法续训到 500k 步仍未追上，训练碰撞高 3.8–6.5 倍", "样本效率")
    add_picture_fit(s12, os.path.join(FIG_DIR, "fig04_e1_learning_curves_v2.png"), 0.35, 0.98, 12.63, 4.58)
    add_card(s12, 0.45, 5.66, 4.00, 1.32, "学得更快（50k 步）", [
        "• 本文方法 50k 步时碰撞率已降到 12.7%（回报 15.1），同期 RecurrentPPO-Lag 为 28.7%。",
    ], accent=TEAL, body_pt=11.5)
    add_card(s12, 4.68, 5.66, 4.00, 1.32, "多给 3.3 倍数据也不够", [
        "• PPO-Lag（26.6%，13.24）与 RecurrentPPO-Lag（35.6%，11.96）在 500k 步时仍未追上。",
    ], accent=BLUE, body_pt=11.5)
    add_card(s12, 8.91, 5.66, 3.97, 1.32, "学习过程本身更安全", [
        "• 本文累计碰撞 1,049 次；无模型 500k 步分别为 3,972 与 6,831 次。",
    ], accent=RED, body_pt=11.5)

    # ==================== E2 ====================
    s13 = new_slide("意图推断：隐状态中“能读出”风格，不等于策略“会用”风格", "意图推断 E2")
    add_picture_fit(s13, os.path.join(FIG_DIR, "fig05_e2_intent_inference_v2.png"), 0.35, 0.98, 12.63, 4.52)
    add_card(s13, 0.45, 5.62, 6.10, 1.36, "探针结果（对 RQ3 的评估）", [
        "• RSSM 探针 41.9%，只略高于单帧（40.1%）；RecPPO 的 LSTM 探针更高（51.8%），闭环碰撞率却高达 40.2%；",
        "• Oracle 版本与本文方法无显著差异，RQ3 只部分成立。",
    ], accent=BLUE, body_pt=11.4)
    add_card(s13, 6.78, 5.62, 6.10, 1.36, "闭环行为", [
        "• 本文策略在保守车前换道（3.7% / 6.2%）多于激进车前（2.7% / 3.2%），有一定选择性；",
        "• PPO-Lag 几乎从不换道（0.0%），退化为被动跟车。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== E3 ====================
    s14 = new_slide("消融实验：每个组件都有用，固定 λ 会“过度安全”", "组件消融 E3")
    add_picture_fit(s14, os.path.join(FIG_DIR, "fig06_e3_ablations_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s14, 0.45, 5.64, 4.00, 1.34, "约束与代价学习", [
        "• 去掉约束：碰撞 14.0% → 30.0%，回报下降 8.70；",
        "• 去掉加权 / 风险采样：碰撞升至 26.4% / 26.0%。",
    ], accent=RED, body_pt=11.4)
    add_card(s14, 4.68, 5.64, 4.00, 1.34, "PID 自适应的价值", [
        "• 固定 λ = 1 碰撞仅 6.8%，但车速降到 16.0 m/s、回报 12.53：约束的目标是“预算内最高效”，不是越安全越好。",
    ], accent=BLUE, body_pt=11.4)
    add_card(s14, 8.91, 5.64, 3.97, 1.34, "多车关系表征", [
        "• 换成 MLP：回报降 5.41、碰撞升至 22.2%；",
        "• 去掉槽位跟踪：训练碰撞增加 55%。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== E4 ====================
    s15 = new_slide("想象时域：模型比恒速外推准，但想得太远会被模型误差“反噬”", "想象时域 E4")
    add_picture_fit(s15, os.path.join(FIG_DIR, "fig07_e4_horizon_and_openloop_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s15, 0.45, 5.64, 6.10, 1.34, "开环预测精度", [
        "• 单步误差 0.236 m，比恒速外推（0.752 m）低 68.6%，代价头 AUROC 0.978；",
        "• 但误差随步数累积：第 5 步约 5.4 m，第 25 步约 46.2 m。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s15, 6.78, 5.64, 6.10, 1.34, "闭环时域权衡", [
        "• H = 3 太短视（回报 12.97）；H = 5 最安全（碰撞 9.8%）；",
        "• H = 25 回报看似最高（20.53），实际代价 0.0586 超出预算：策略学会了利用模型的错误。",
    ], accent=RED, body_pt=11.4)

    # ==================== E5 ====================
    s16 = new_slide("分布外泛化：规则方法在强噪声下崩溃到 72%，带记忆的世界模型更稳", "分布外泛化 E5")
    add_picture_fit(s16, os.path.join(FIG_DIR, "fig08_e5_ood_continuous_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s16, 0.45, 5.64, 4.00, 1.34, "激进车越来越多", [
        "• 0%–80% 范围内，本文方法始终是学习方法中碰撞率最低的（11.2%–20.0%）。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s16, 4.68, 5.64, 4.00, 1.34, "传感器噪声：最有意思的反转", [
        "• 规则基线碰撞 8% → 72%（回报 9.9）；本文依靠 RSSM 时序滤波维持 45.2%，回报 12.4 反超。",
    ], accent=RED, body_pt=11.4)
    add_card(s16, 8.91, 5.64, 3.97, 1.34, "未见过的急刹与拥堵", [
        "• 8% 急刹下本文 18.8%，PPO-Lag 32.8%；44 辆车的极端拥堵下所有方法都失效。",
    ], accent=BLUE, body_pt=11.4)

    # ==================== E6 ====================
    s17 = new_slide("安全层归因：规则护盾把碰撞率降到 3.0%，单模型“想象拦截”反而更危险", "安全层 E6")
    add_picture_fit(s17, os.path.join(FIG_DIR, "fig09_e6_safety_layers_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s17, 0.45, 5.64, 6.10, 1.34, "学习策略 + 解析护盾互补", [
        "• 本文 + TTC 护盾：碰撞 3.0%（标准）/ 3.6%（70% 激进车），回报 18.37 / 22.08；",
        "• “一直保持车道 + 护盾”仍有 74% 碰撞：护盾只能兜底，替代不了好的策略。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s17, 6.78, 5.64, 6.10, 1.34, "负面发现：单模型想象拦截不可靠", [
        "• 碰撞率反而从 14.0% 升到 23.2%（高密车流 50.0% → 60.2%）；",
        "• 单一模型没有“我不确定”的能力，没见过的情况下反事实预测会出错。",
    ], accent=RED, body_pt=11.4)

    # ==================== E7 ====================
    s18 = new_slide("专家预热：少量示范 + 自主探索，比单纯模仿更有效", "专家预热 E7")
    add_picture_fit(s18, os.path.join(FIG_DIR, "fig10_e7_warmstart_v2.png"), 0.35, 0.98, 12.63, 4.52)
    add_card(s18, 0.45, 5.64, 6.10, 1.34, "纯模仿学习的分布偏移", [
        "• 只用 5k 步专家数据做行为克隆：碰撞率 56.0%，回报 10.81；",
        "• 一旦偏离专家走过的状态，就没有纠错能力。",
    ], accent=RED, body_pt=11.4)
    add_card(s18, 6.78, 5.64, 6.10, 1.34, "同样 150k 总预算下的预热（5k + 145k）", [
        "• 用 5k 专家数据预热世界模型后再在线学习；",
        "• 碰撞降到 12.4%、回报 17.21，训练累计碰撞 1,049 → 895（-14.7%）。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== CASE STUDY ====================
    s19 = new_slide("案例剖析：成功的“先让后超” vs 连续变道时的预测失误", "案例剖析")
    add_picture_fit(s19, os.path.join(FIG_DIR, "fig11_case_studies_v2.png"), 0.35, 0.96, 12.63, 4.58)
    add_card(s19, 0.45, 5.64, 6.10, 1.34, "成功案例（种子 1000010，上行）", [
        "• 前方慢车与邻道激进车交织：先减速让行，再抓住间隙完成 2 次超车（回报 27.1，零碰撞）；",
        "• 同一场景下，无约束 Dreamer（30.0 s）与 RecPPO-Lag（25.0 s）都追尾了。",
    ], accent=TEAL, body_pt=11.3)
    add_card(s19, 6.78, 5.64, 6.10, 1.34, "失败案例（种子 1000080，下行）", [
        "• 连续第二次左变道：模型预测代价 0.003，实际 0.65（前一步对左变道的预测还是 0.68）；",
        "• 对当前状态的识别并不滞后（0.79 vs 0.65）；加 TTC 护盾后恰好否决这一步，全程无撞。",
    ], accent=RED, body_pt=11.3)

    # ==================== VIDEO SLIDES ====================
    def video_pair(title, tag, left, right):
        s = new_slide(title, tag)
        for x0, (mp4, poster_idx, card_title, lines, accent) in zip((0.45, 6.83), (left, right)):
            posters.append(add_video(s, os.path.join(VID_DIR, mp4), x0, 1.02, 6.05, 3.40, poster_idx))
            add_card(s, x0, 4.58, 6.05, 2.38, card_title, lines + [f"• 文件：videos_v2/{mp4}"], accent=accent, body_pt=11.4)
        return s

    video_pair("演示一：同一场景三种方法对比，以及世界模型“想象 vs 现实”", "视频演示一",
               ("demo_comparison_v2.mp4", 150, "三种方法同场景对比（种子 1000010，2 倍速）", [
                   "• 上：本文方法先减速让行，再抓住间隙超车，全程零碰撞；",
                   "• 中 / 下：无约束 Dreamer 与 RecurrentPPO-Lag 在同样的车流中都追尾了。",
               ], TEAL),
               ("imagination_vs_reality_v2.mp4", 40, "15 步纯开环想象 vs 现实（实时播放）", [
                   "• 黄色框是世界模型想象的他车位置，绿色是真实位置，橙色叉是恒速外推；",
                   "• 底部曲线：想象中的代价 vs 真实代价，越往后想象越不准。",
               ], BLUE))
    video_pair("演示二：失败案例与护盾反事实，以及模型如何“感知”风险", "视频演示二",
               ("demo_failure_shield_v2.mp4", 205, "失败案例（种子 1000080，2 倍速）", [
                   "• 上：无护盾时连续两次左变道，在 21.0 s 发生侧碰；",
                   "• 下：加 TTC 护盾后在 20.0 s 否决第二次变道（黄框提示），全程无撞。",
               ], RED),
               ("demo_risk_awareness_v2.mp4", 60, "风险感知曲线（种子 1000012，2 倍速）", [
                   "• 下方实时曲线：真实代价、代价头对当前状态的估计、对所选动作的 1 步前瞻预测；",
                   "• 4.5–6.5 s 的危险时段中，模型的预测与真实风险同步升降。",
               ], AMBER))
    video_pair("演示三：强噪声下的鲁棒性，以及有模型 vs 无模型的约束学习", "视频演示三",
               ("demo_noise_robustness_v2.mp4", 120, "强传感器噪声（σ = 0.06，目标丢失 15%）", [
                   "• 上：本文方法依靠循环记忆滤波，安全跑满 30 s（回报 37.1）；",
                   "• 下：同观测规则基线依赖精确输入，在 11.5 s 追尾。",
               ], NAVY),
               ("demo_vs_ppolag_v2.mp4", 150, "本文 vs PPO-Lag（种子 1000023）", [
                   "• 上：本文方法主动寻找间隙超车，平均车速 22.1 m/s（回报 30.6）；",
                   "• 下：PPO-Lag 全程不换道、低速跟车（15.9 m/s，回报 13.7）。",
               ], BLUE))
    video_pair("演示四：分布外车流中“学习策略 + 解析护盾”的分层安全", "视频演示四",
               ("demo_ood_aggr70_shield_v2.mp4", 150, "70% 激进车（训练时为 40%，种子 1000018）", [
                   "• 上：本文 + TTC 护盾平稳通过（护盾在必要时介入）；",
                   "• 下：无约束 PPO 在密集的激进车群中发生碰撞。",
               ], TEAL),
               ("demo_dense_shield_v2.mp4", 150, "高密度车流（40 辆车，种子 1000007）", [
                   "• 上：本文方法不加护盾，在 12.0 s 不安全切入；",
                   "• 下：同一策略加 TTC 护盾后安全跑满 30 s（回报 36.5）。",
               ], RED))

    # ==================== REFLECTION 1 ====================
    s24 = new_slide("学习体会一：几个强化学习核心思想，在自己的数据里“活”了起来", "学习体会一")
    add_card(s24, 0.45, 1.05, 6.08, 2.82, "1. 世界模型：把试错从现实搬进想象", [
        "• 课上学 Dyna 时只觉得“先学模型再规划”很自然；做完 E1 才体会到它的分量：同样 150k 步，本文只撞了 1,049 次；",
        "• 对安全关键的机器人，样本效率不只是速度问题，更是“学习过程本身是否安全”的问题。",
    ], accent=TEAL, body_pt=11.8)
    add_card(s24, 6.80, 1.05, 6.08, 2.82, "2. 安全应该是约束，而不是一个固定惩罚", [
        "• 固定惩罚太小学不会避让，太大又过度保守（固定 λ = 1 正是如此）；",
        "• λ 的 PID 调节本身就是一个以代价为被控量的反馈控制回路——强化学习内部也藏着经典控制。",
    ], accent=BLUE, body_pt=11.8)
    add_card(s24, 0.45, 4.08, 6.08, 2.85, "3. 为什么同样的约束在 PPO 上不起作用", [
        "• 把奖励和代价揉成 r − λc，λ 一变，单一 Critic 的目标就跟着漂移；",
        "• 把奖励价值和代价价值分开学，目标就平稳了：一个看似很小的结构选择，决定了算法能否稳定收敛。",
    ], accent=AMBER, body_pt=11.8)
    add_card(s24, 6.80, 4.08, 6.08, 2.85, "4. 想象时域与 n 步 TD 是同一种权衡", [
        "• 想得太短，短视；想得太长，模型误差累积，策略会利用模型的错误（H = 25 超预算）；",
        "• 这和课上 n 步 TD 的偏差-方差权衡如出一辙，只是“方差”换成了“模型误差”。",
    ], accent=NAVY, body_pt=11.8)

    # ==================== REFLECTION 2 ====================
    s25 = new_slide("学习体会二：先验知识、表征与负面结果带给我的思考", "学习体会二")
    add_card(s25, 0.45, 1.05, 6.08, 2.82, "1. 先确认问题本身定义对了", [
        "• v1 中激进车会“自杀式撞击”，算法学到的“安全”其实是在适应一个有漏洞的环境；",
        "• 强化学习会忠实地利用环境中的每一个漏洞，所以在怪罪算法之前，先检查环境与奖励。",
    ], accent=RED, body_pt=11.8)
    add_card(s25, 6.80, 1.05, 6.08, 2.82, "2. 先验知识的价值", [
        "• 既然知道车辆大致匀速，就只让网络学偏离匀速的部分，误差降低了一个数量级；",
        "• 规则基线在无噪声时依然最强：学习不是要取代人类知识，而是和它结合（学习策略 + 规则护盾）。",
    ], accent=TEAL, body_pt=11.8)
    add_card(s25, 0.45, 4.08, 6.08, 2.85, "3. “包含信息”不等于“利用信息”", [
        "• LSTM 隐状态的风格探针准确率更高，闭环却更差；",
        "• 无监督的重构目标不会自动产生人类期望的语义结构，想推断意图需要更有针对性的学习目标。",
    ], accent=BLUE, body_pt=11.8)
    add_card(s25, 6.80, 4.08, 6.08, 2.85, "4. 负面结果往往最有信息量", [
        "• 单模型想象拦截反而更危险 → 说明了不确定性估计的重要性；",
        "• 规则基线在无噪声时更强 → 引出了噪声实验中的反转。保留它们，结论反而更完整。",
    ], accent=AMBER, body_pt=11.8)

    # ==================== LIMITATIONS ====================
    s26 = new_slide("局限与展望", "局限与展望")
    lims = [
        ("1. 无噪声时仍不如经典规则", "无噪声环境中 IDM+MOBIL（回报 29.29，碰撞 8.0%）仍优于所有学习方法；未来可尝试残差强化学习，在规则策略上学习修正量。", RED),
        ("2. 仿真简化", "2D 运动学、2 Hz 离散动作，驾驶风格只有 3 类且固定；未来可扩展到连续控制与更真实的驾驶员模型。", AMBER),
        ("3. 统计功效有限", "只有 5 个种子：本文与 RecurrentPPO-Lag 的碰撞率差 26.2 个百分点，校正后 p = 0.063 处于边界；增加种子可得到更确定的结论。", BLUE),
        ("4. 意图表征不够清晰", "隐状态中的风格信息有限；可以引入对比学习或显式的意图推断目标。", NAVY),
        ("5. 模型护盾缺少不确定性估计", "单模型拦截会失效；可用多个世界模型组成集成，根据预测分歧判断“不确定”，此时退回解析护盾。", TEAL),
    ]
    for i, (lt, lb, col) in enumerate(lims):
        add_card(s26, 0.45, 1.05 + i * 1.18, 12.43, 1.06, lt, [lb], accent=col, body_pt=11.8)

    # ==================== INTEGRITY ====================
    s27 = new_slide("开源引用、数据来源与 AI 辅助工具使用说明", "学术诚信")
    add_card(s27, 0.45, 1.08, 6.08, 5.82, "开源组件与数据来源", [
        "• 底层依赖为公开开源库：Gymnasium、highway-env、PyTorch、Stable-Baselines3、sb3-contrib、NumPy、SciPy、Matplotlib；",
        "• 本项目自主实现：异质交互环境与责任归因、世界模型全部模块、PID-Lagrangian 包装、评测分析与视频渲染脚本（src/、scripts/）；",
        "• 所有实验数据均来自真实运行，原始结果保存在 results_v2/；第一版实验完整保留在 archive_v1/。",
    ], accent=NAVY, body_pt=12.4)
    add_card(s27, 6.80, 1.08, 6.08, 5.82, "AI 辅助工具使用说明", [
        "• 项目中使用了 AI 编程与写作助手（大语言模型），用于：",
        "  1. 审视第一版实验的缺陷，完善第二版实验方案；",
        "  2. 辅助编写环境、模型、统计与可视化脚本，协助排查代码错误；",
        "  3. 报告与汇报稿的文字润色与排版。",
        "• 选题、实验设计、结果核验与最终结论由本人主导并负责。",
    ], accent=TEAL, body_pt=12.4)

    # ==================== CONCLUSION ====================
    s28 = new_slide("总结：先想象再行动、把安全当约束，并清楚它的边界", "总结与文献")
    add_card(s28, 0.45, 1.08, 6.25, 5.85, "三点结论", [
        "1. 世界模型显著降低了学习过程中的真实风险：150k 步下回报最高（16.76）、碰撞率最低（14.0%）、训练碰撞最少（1,049），是唯一满足代价预算的学习方法；无模型方法续训到 500k 步仍未追上。",
        "2. 约束的效果取决于价值函数结构：PID-Lagrangian 在双 Critic 的世界模型中显著降撞 16.0 个百分点，在单一价值函数的无模型方法中几乎无效。",
        "3. 模型、时域与安全层需要协同：想象过长会被模型误差反噬（H = 5 最安全）；单一模型对罕见动作的预测仍会出错；可靠的安全来自“约束学习策略 + 解析护盾”（碰撞率 3.0%）。",
    ], accent=TEAL, body_pt=12.0)
    add_card(s28, 6.95, 1.08, 5.93, 5.85, "主要参考文献", [
        "[1] Sutton & Barto. Reinforcement Learning: An Introduction (2nd ed.). 2018.",
        "[2] Hafner et al. Mastering Diverse Domains through World Models (DreamerV3). 2023.",
        "[3] Huang et al. SafeDreamer: Safe RL with World Models. ICLR 2024.",
        "[4] Stooke, Achiam & Abbeel. Responsive Safety in RL by PID Lagrangian Methods. ICML 2020.",
        "[5] Leurent & Mercat. Social Attention for Autonomous Decision-Making in Dense Traffic. 2019.",
        "[6] Goodall & Belardinelli. Approximate Shielding of Atari Agents for Safe Exploration. AAMAS 2023.",
        "[7] Schulman et al. Proximal Policy Optimization Algorithms. 2017.",
        "[8] Treiber et al. Congested Traffic States (IDM). Phys. Rev. E, 2000.",
        "[9] Kesting et al. General Lane-Changing Model MOBIL. 2007.",
    ], accent=NAVY, body_pt=10.6)

    assert PAGE[0] == TOTAL, f"TOTAL={TOTAL} but built {PAGE[0]} slides"
    out_pptx = os.path.join(REP_DIR, "作业三_PPT_2452628_倪绍鑫.pptx")
    prs.save(out_pptx)
    for p_tmp in posters:
        if os.path.exists(p_tmp):
            os.remove(p_tmp)
    print(f"Saved {TOTAL}-slide PPT: {out_pptx}", flush=True)


if __name__ == "__main__":
    main()
