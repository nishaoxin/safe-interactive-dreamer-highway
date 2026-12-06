"""Build comprehensive 27-slide academic PPT v2 with all 3 embedded MP4 videos, case studies,
pseudocode, formal CMDP modeling, 2 dedicated personal reflection slides, and academic integrity statement.

Output: `report_v2/作业三_PPT_2452628_倪绍鑫.pptx` (ready for Canvas submission)

Design rules strictly enforced:
- Every slide title states a concrete conclusion (NO internal P0/P1/P2 labels)
- Consistent Navy (#0F2942) + Teal (#00897B) + Light Slate (#F4F7FA) academic visual system
- All embedded figures use unified Okabe-Ito colorblind-safe palette & 95% Bootstrap CIs
- Embeds ALL 3 H.264 MP4 videos (`demo_comparison_v2.mp4`, `imagination_vs_reality_v2.mp4`, `demo_ood_aggr70_shield_v2.mp4`)
- Zero forbidden boastful words (`显著` strictly reserved for Holm-corrected p_holm < 0.05)
"""

from __future__ import annotations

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


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 27

    # ==================== SLIDE 1: COVER ====================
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
    r2 = p2.add_run(); r2.text = "Risk-Aware Latent World Model and Constrained Imagination RL for Interactive Highway Lane-Changing"
    r2.font.name = FONT_EN; r2.font.size = Pt(15.5); r2.font.color.rgb = RGBColor(186, 204, 220)

    meta_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(4.88), Inches(11.5), Inches(1.78))
    meta_box.adjustments[0] = 0.04
    meta_box.fill.solid(); meta_box.fill.fore_color.rgb = RGBColor(23, 56, 88); meta_box.line.color.rgb = TEAL
    mtf = meta_box.text_frame; mtf.word_wrap = True; mtf.margin_left = Inches(0.28); mtf.margin_top = Inches(0.18)
    # Highway motif (top-right): 3 lanes, an ego car and NPCs in the deck's style colours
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
        "算力实绩：4 × NVIDIA H20-3e 集群 · 201 次完整训练 + 497 项并行评测 · 零失败完成（13.44 hr）",
        "实验纪律：先预登记再冻结代码（服务器 Git 提交 b192873）后运行 · 5 种子 × 100 配对回合 · Holm-Bonferroni 校正",
    ]):
        pm = mtf.paragraphs[0] if idx_m == 0 else mtf.add_paragraph()
        pm.alignment = PP_ALIGN.LEFT; pm.space_after = Pt(7)
        rm = pm.add_run(); rm.text = ln_txt; rm.font.name = FONT_CN; rm.font.size = Pt(13.5); rm.font.color.rgb = WHITE

    # ==================== SLIDE 2: PROBLEM & RQ1-RQ5 ====================
    s2 = prs.slides.add_slide(blank); set_slide_bg(s2, WHITE)
    add_header(s2, "高速交互换道面临试错代价、风格不可见与安全约束三重挑战", "01 问题与 RQ", 2, TOTAL)
    add_card(s2, 0.45, 1.05, 5.85, 2.78, "课程理论映射（《机器人智能控制》W8 课件）", [
        "• 分层控制（第 8 / 52 页）：高层 DiscreteMetaAction 输出换道/调速决策，底层控制器负责连续转向与加减速跟踪；",
        "• 世界模型与想象规划（第 39 / 48 页）：利用潜空间多步想象降低真实试错，并系统检验复合误差与想象时域 H 的权衡；",
        "• 范式对比与安全约束（第 49 页）：在统一 CMDP 代价预算下开展有模型 vs 无模型、有约束 vs 无约束的 2×2 因子化验证。",
    ], accent=NAVY, body_pt=12.0)
    add_card(s2, 0.45, 4.02, 5.85, 2.90, "三大核心工程痛点与技术抓手", [
        "1. 真实碰撞试错代价高 → 样本高效的潜在世界模型 + 潜空间想象强化学习；",
        "2. 周围车辆驾驶风格不可观测（保守礼让 vs 激进阻挡）→ 8 持久槽位跟踪 + 实体自注意力 + 离散 RSSM 循环记忆；",
        "3. 模型偏差易被策略钻空子 → 物理锚定残差动力学头 + 稠密加权代价头 + PID-Lagrangian 约束 + 解析护盾对照。",
    ], accent=TEAL, body_pt=12.0)
    add_card(s2, 6.55, 1.05, 6.33, 5.87, "五个预登记核心研究问题（RQ1–RQ5）", [
        "• RQ1（样本效率与在线风险）：在 150k 步预算及无模型 500k 续跑对照下，世界模型能否以更低训练碰撞获得更优安全-效率权衡？",
        "• RQ2（2×2 因子化安全机制）：在完全相同的代价预算 d = 0.040 下，PID-Lagrangian 在有模型和无模型两类框架中是否都有效？",
        "• RQ3（隐风格推断证据）：RSSM 隐状态是否编码了不可见的他车风格？线性探针精度、行为指纹与 Oracle 缺口呈现何种关系？",
        "• RQ4（想象时域与模型偏差）：当残差世界模型超越恒速 CV 基线后，闭环性能与安全性随 H ∈ {3, 5, 10, 15, 25} 如何演变？",
        "• RQ5（执行期安全层归因）：解析 TTC 护盾与单模型想象拦截各自贡献多少安全收益？单模型拦截是否具备可靠安全保障？",
    ], accent=BLUE, body_pt=12.6)

    # ==================== SLIDE 3: RELATED WORK & OPEN-SOURCE VS SELF-DEVELOPED ====================
    s3 = prs.slides.add_slide(blank); set_slide_bg(s3, WHITE)
    add_header(s3, "明确界定前人算法借鉴、开源底层依赖与本项目自主实现边界", "02 文献与分工", 3, TOTAL)
    add_styled_table(
        s3, 0.45, 1.05, 12.43, 2.95,
        ["前人代表工作", "借鉴的核心机制", "本项目在 v2 中的系统整合与重点验证"],
        [
            ["Social Attention (2019)", "多头自注意力编码车-车空间关系", "耦合 8 持久槽位跟踪与近距驱逐规则，并在 E3 中对照 MLP 编码器与按距离排序观测"],
            ["DreamerV3 (2023)", "离散分类 RSSM、自由比特 KL、symlog 回归", "提出物理锚定逐槽位残差动力学头 CV(o)+Δ 与米制损失，攻克低维直接解码器难敌 CV 缺陷"],
            ["SafeDreamer / PID-Lag", "潜空间解耦双 Critic 与 PID 乘子调节", "增加稠密 TTC/间隙加权代价与 35% 风险偏置采样，建立同预算 2×2 无模型对照（PPO-Lag/RecPPO-Lag）"],
            ["Approx. Shielding (2023)", "利用学习世界模型执行期前瞻过滤动作", "与解析运动学 RuleTTCShield 及 KeepLane 平凡策略并列评测，揭示单模型拦截失效边界（E6）"],
        ],
        col_widths=[2.45, 3.85, 6.13], font_pt=11.0,
    )
    add_styled_table(
        s3, 0.45, 4.18, 12.43, 2.75,
        ["系统模块", "复用的开源框架 / 工具库", "本项目自主设计与实现代码（src/ 与 scripts/）"],
        [
            ["仿真与异质交互", "Gymnasium / highway-env 底层车道与运动学", "自研 Env v2：三阶段异质交互（保守/正常/激进）+ 急刹延迟 + 持久槽位 + 稠密代价 + 责任归因"],
            ["世界模型与安全 RL", "PyTorch 2.7 基础张量与自动微分", "从零完整手写 PyTorch 实现：EntityAttentionEncoder、DiscreteRSSM、ResidualDynamicsHead、双 Critic、PID-Lag、E7 预热"],
            ["无模型与规则基线", "SB3 / sb3-contrib（PPO / RecPPO / DQN）", "自写 PID-Lagrangian 回调注入同预算奖励塑形；自实现同观测 / 特权 / 风格感知 3 套 IDM+MOBIL 规则基线"],
            ["评测与工程流水线", "NumPy / SciPy / Matplotlib / ImageIO", "自写 4×H20 LPT 并行调度器、5 种子分层 Bootstrap + Holm 统计脚本、11 张学术图与 3 段渲染视频"],
        ],
        col_widths=[2.15, 3.65, 6.63], highlight_rows={0, 1}, font_pt=10.8,
    )

    # ==================== SLIDE 4: V1 CRITIQUE & 3 HARD GATES ====================
    s4 = prs.slides.add_slide(blank); set_slide_bg(s4, WHITE)
    add_header(s4, "v1 预实验暴露物理漏洞与对照缺失，驱动 v2 建立三道前置硬门控", "03 v1 复盘与门控", 4, TOTAL)
    add_card(s4, 0.45, 1.05, 6.05, 2.78, "v1 预实验暴露的 4 项关键问题（完整归档于 archive_v1/）", [
        "1. 非物理自杀撞击：v1 激进车在自车已切入后仍以 +3.5 m/s² 加速追尾且无急刹，碰撞未区分自车/他车责任；",
        "2. 对照不公平与盲区：缺少同预算 PPO-Lag / RecPPO-Lag 基线；6 槽位无驱逐致同观测规则碰撞虚高至 26%；",
        "3. 预算与功效不足：仅 25k 步 × 3 种子，无模型基线远未收敛且缺乏公平超参搜索；",
        "4. 世界模型未对标 CV：开环预测未拆分持续槽位与新入槽位，未验证能否超过恒速外推。",
    ], accent=RED, body_pt=11.8)
    add_card(s4, 6.80, 1.05, 6.08, 2.78, "v2 系统性重构方案（先过门控再跑 4×H20 正式实验）", [
        "1. 三阶段交互物理 + 责任归因：Stage A/B/C 状态机 + 真实急刹（-6.8 m/s²）+ 人类延迟（p_late=0.75）+ T_c=2 s 责任判定；",
        "2. 公平 2×2 + 8 持久槽位：补齐 PPO-Lag / RecPPO-Lag / Oracle / 3 规则基线，8 槽位 + 近距驱逐消除盲区；",
        "3. 公平调参与统计纪律：12 配置随机调参（独立种子）+ 150k 主训 / 500k 续跑 × 5 种子 + 100 配对回合 + Holm 校正；",
        "4. 物理锚定残差世界模型：先通过 Gate G3（1 步 0.266 m < CV 0.691 m）再冻结代码启动大规模训练。",
    ], accent=TEAL, body_pt=11.8)
    add_styled_table(
        s4, 0.45, 4.05, 12.43, 2.85,
        ["前置硬门控", "冻结验收标准", "v2 实测验收结果（docs/gates.md）", "结论"],
        [
            ["Gate G1：环境与 VoI", "无自杀撞击；Style-Aware 帕累托支配 Style-Agnostic；同观测规则全责碰撞 ∈ [2%, 15%]", "保守 0% 撞；Style-Aware 0.0% @ 22.49 m/s 支配 4.0%；idm_same_obs = 9.0% → 冻结 d = 0.040", "PASS"],
            ["Gate G2：迁移与调度", "本地/服务器同种子逐位一致；4 类算法端到端调度冒烟 0 失败", "跨平台轨迹哈希逐位一致 sha16=715359a4030cea33；4/4 冒烟 1.1 min 通过", "PASS"],
            ["Gate G3：世界模型", "≥200 序列持续槽位 1 步先验 RMSE < 恒速 CV 基线；高风险代价 AUROC 良好", "单步残差先验 0.266 m vs CV 0.691 m（-61.5%）；纯开环第 2–20 步均优于 CV；AUROC = 0.936", "PASS"],
        ],
        col_widths=[2.25, 4.20, 4.98, 1.00], highlight_rows={0, 1, 2}, font_pt=11.0,
    )

    # ==================== SLIDE 5: FORMAL CMDP MODELING (NEW) ====================
    s5 = prs.slides.add_slide(blank); set_slide_bg(s5, WHITE)
    add_header(s5, "形式化为部分可观测受限马尔可夫决策过程（POMDP / CMDP）", "04 问题建模", 5, TOTAL)
    add_card(s5, 0.45, 1.05, 6.10, 2.25, "CMDP 八元组与优化目标", [
        "• 定义 M = (S, O, A, P, R, C, γ=0.99, d=0.040)，决策步长 Δt = 0.5 s（2 Hz 决策，10 Hz 物理，T_max = 60 步 / 30 s）；",
        "• 隐状态 S 含 28 辆他车连续运动学与不可见风格标签 z^(i) ∈ {保守 30%, 正常 40%, 激进 30%}；",
        "• 目标：max_π E[∑ γ^t R(s_t, a_t)]，满足约束 E[(1/T) ∑ C(s_t, a_t)] ≤ d = 0.040；",
        "• 终止：ego.crashed 或驶出道路立即终止（R = -10.0, C = 1.0）；安全跑满 30 s 截断。",
    ], accent=NAVY, body_pt=11.4)
    add_card(s5, 6.78, 1.05, 6.10, 2.25, "分层离散元动作、任务奖励与稠密代价", [
        "• 动作 A = {0:左换道, 1:保持, 2:右换道, 3:加速, 4:减速}，由底层 PD/IDM 跟踪执行；",
        "• 任务奖励：R = clip((v - 12)/(34 - 12), 0, 1) + 0.05 - 0.02·I[换道]（碰撞为 -10.0）；",
        "• 稠密代价 C ∈ [0,1]：基于碰撞时间 TTC（阈值 2.5 s）与车头时距 Gap（1.2 s）横向加权连续融合，碰撞置 1.0；",
        "• 责任归因：碰撞时回溯 T_c = 2.0 s，区分自车全责（切入/追尾）与他车追尾。",
    ], accent=TEAL, body_pt=11.4)
    add_styled_table(
        s5, 0.45, 3.50, 12.43, 3.45,
        ["局部观测槽位（形状 9 × 10，归一化至 [-5, 5]）", "维 0", "维 1–2", "维 3–4", "维 5–6", "维 7–8", "维 9"],
        [
            ["槽 0（自车 Ego）", "存在=1", "0, 0", "(vx-25)/15, vy/5", "车道号/3, 目标车道差", "航向 sinψ, 速度比", "0（基准）"],
            ["槽 1–8（持久槽位他车，[-44, +91] m）", "存在 {0,1}", "相对纵/横距 dx/100, dy/16", "相对纵/横速 Δvx/15, Δvy/5", "航向 sinψ, 横向偏移/4", "相对加速度 Δax/5, TTC 倒数", "槽位驻留时长 age/10"],
            ["Oracle 特权对照（仅 E1/E2 上界）", "同上", "同上", "同上", "同上", "同上", "额外拼接 3 维风格 one-hot（13 维）"],
        ],
        col_widths=[3.25, 1.15, 1.85, 1.85, 1.55, 1.55, 1.23], highlight_rows={1}, font_pt=10.4,
    )

    # ==================== SLIDE 6: ENV V2 & VOI (GATE G1) ====================
    s6 = prs.slides.add_slide(blank); set_slide_bg(s6, WHITE)
    add_header(s6, "三阶段交互消除自杀撞击，已知风格策略严格帕累托支配风格无关基线", "05 环境与 VoI", 6, TOTAL)
    add_picture_fit(s6, os.path.join(FIG_DIR, "fig02_gate_g1_voi_v2.png"), 0.40, 1.00, 12.50, 4.55)
    add_card(s6, 0.45, 5.65, 3.95, 1.32, "物理真实性验证（左图）", [
        "• 保守车全部 15 组均 0% 碰撞；",
        "• 激进车 >=16 m 紧急制动成功，彻底消除 v1 漏洞。",
    ], accent=BLUE, body_pt=11.5)
    add_card(s6, 4.68, 5.65, 4.05, 1.32, "VoI 帕累托支配（右图）", [
        "• Style-Aware 达 0.0% 碰撞 @ 22.49 m/s；",
        "• 严格支配 Style-Agnostic（4.0% @ 22.51 m/s）。",
    ], accent=TEAL, body_pt=11.5)
    add_card(s6, 9.00, 5.65, 3.88, 1.32, "难度标定与冻结预算", [
        "• idm_same_obs 全责碰撞 9.0%（目标 2–15%）；",
        "• 冻结共享安全预算 d = 1.5×0.0266 = 0.040。",
    ], accent=NAVY, body_pt=11.5)

    # ==================== SLIDE 7: GATE G3 WORLD MODEL DIAGNOSIS (NEW) ====================
    s7 = prs.slides.add_slide(blank); set_slide_bg(s7, WHITE)
    add_header(s7, "物理锚定残差头加米制损失攻克直接解码器缺陷，Gate G3 单步误差较 CV 降 61.5%", "06 世界模型诊断", 7, TOTAL)
    add_picture_fit(s7, os.path.join(FIG_DIR, "fig_gate_g3_wm_diag.png"), 0.40, 1.00, 12.50, 4.52)
    add_card(s7, 0.45, 5.62, 4.00, 1.35, "诊断发现直接解码器痛点", [
        "• 首次 30k 诊断中，直接坐标解码器 1 步先验达 1.564 m，惜败恒速 CV 基线（1.532 m）；",
        "• 根因：归一化 dx/100 残差平方仅 10⁻⁵ 量级。",
    ], accent=RED, body_pt=11.2)
    add_card(s7, 4.68, 5.62, 4.00, 1.35, "米制物理锚定残差头修复", [
        "• 改为 o_hat = CV(o_{t-1}) + Δ(prior, o_{t-1})，末层零初始化并还原米/米每秒量纲计算 MSE；",
        "• 屏蔽驱逐新入槽位（age < 0.08）防跳变污染。",
    ], accent=TEAL, body_pt=11.2)
    add_card(s7, 8.91, 5.62, 3.97, 1.35, "Gate G3 复测一举通过", [
        "• 30k：单步 0.266 vs CV 0.691 m（-61.5%），开环第 2–20 步优于 CV；",
        "• 150k：单步 0.236 vs CV 0.752 m（-68.6%），AUROC 0.978。",
    ], accent=BLUE, body_pt=11.2)

    # ==================== SLIDE 8: ARCHITECTURE & 2.80M PARAMETERS ====================
    s8 = prs.slides.add_slide(blank); set_slide_bg(s8, WHITE)
    add_header(s8, "融合实体注意力、残差世界模型与解耦双 Critic（总计 2.80M 参数）", "07 系统架构", 8, TOTAL)
    add_picture_fit(s8, os.path.join(FIG_DIR, "fig01_architecture_v2.png"), 0.35, 0.96, 8.55, 5.95)
    add_styled_table(
        s8, 9.02, 1.02, 3.86, 3.98,
        ["核心子模块", "参数量", "占比"],
        [
            ["EntityAttentionEncoder", "287,168", "10.3%"],
            ["DiscreteRSSM (16×16)", "792,576", "28.3%"],
            ["ObsDecoder", "221,274", "7.9%"],
            ["ResidualDynamicsHead", "307,657", "11.0%"],
            ["Reward + Continue", "396,802", "14.2%"],
            ["CostHead (加权 BCE)", "198,401", "7.1%"],
            ["DiscreteActor (5 动作)", "199,429", "7.1%"],
            ["Dual Critics (V_R, V_C)", "396,802", "14.2%"],
            ["合计可训练参数", "2,800,109", "100%"],
        ],
        col_widths=[2.12, 0.98, 0.76], highlight_rows={3, 8}, font_pt=9.6,
    )
    add_card(s8, 9.02, 5.14, 3.86, 1.82, "三大关键架构协同", [
        "• 残差动力学：锚定运动学先验；",
        "• 风险过采样(35%) + 1/5/15 加权代价；",
        "• 解耦双 Critic 隔离 λ 漂移干扰。",
    ], accent=TEAL, body_pt=11.0, title_pt=12.0)

    # ==================== SLIDE 9: ALGORITHM 1 PSEUDOCODE & EQUATIONS (NEW) ====================
    s9 = prs.slides.add_slide(blank); set_slide_bg(s9, WHITE)
    add_header(s9, "Safe-Interactive Dreamer 算法主循环与约束想象核心数学更新", "08 伪代码与公式", 9, TOTAL)
    add_card(s9, 0.45, 1.05, 6.45, 5.90, "Algorithm 1: Safe-Interactive Dreamer 主训练循环", [
        "Init: WorldModel φ, Actor θ, Critics (V_R, V_C), Replay D, λ=0, I_c=0",
        "1: Warm-up: 收集 1,000 步随机序列 (E7 为 5k 专家离线预热 800 步)",
        "2: for env_step = 1 to N_total (150,000) do",
        "3:   e_t = EntityAttentionEncoder(o_t)",
        "4:   h_t, z_t ~ Posterior(h_{t-1}, z_{t-1}, a_{t-1}, e_t)",
        "5:   a_t ~ π_θ(· | h_t, z_t)  [1% 均匀混合探索]",
        "6:   执行 a_t 得 (o_{t+1}, r_t, c_t, done_t) 并写入序列回放缓冲区 D",
        "7:   if env_step mod 4 == 0 then  // 训练步与交互步比 1:4",
        "8:     从 D 采样 L=24 序列批（35% 风险偏置：优先含 c>=0.25 或碰撞）",
        "9:     最小化 L_WM = L_obs + w_res·L_res + 2L_rew + L_cont + w_cost·L_cost + L_KL",
        "10:    冻结 φ，从后验状态批采样最多 256 个起点展开 H 步潜空间想象",
        "11:    分别预测 (r_hat, c_hat, γ_hat)，计算回报与代价 λ-Return (G^R, G^C)",
        "12:    更新解耦双 Critic (symlog V_R, softplus V_C) + EMA 目标网络",
        "13:    组合归一化优势 A^total = (A^R - λ·A^C)/(1 + 0.35λ) 更新 Actor θ",
        "14:    PID 更新乘子：Δ_c = c_bar_imag - d，I_c ← clip(I_c + Δ_c, 0, I_max)",
        "15:    λ ← clip(K_p·max(Δ_c, 0) + K_i·I_c + K_d·max(Δ_c - Δ_prev, 0), 0, λ_max)",
        "16: end for",
    ], accent=NAVY, bg=CODE_BG, body_pt=10.2, title_pt=12.5, mono=True)
    add_card(s9, 7.12, 1.05, 5.76, 1.85, "1. 物理锚定米制残差损失（屏蔽新入驱逐槽位）", [
        "• o_hat_t = CV(o_{t-1}) + Δ_φ(s_prior_t, o_{t-1})；",
        "• 在持久掩码 M_p（age_norm ≥ 0.08）上还原米制坐标与速度误差：",
        "  L_res = Mean_{M_p}[ 0.5(Δx²+Δy²) + 0.15(Δvx²+Δvy²) + 1.5·L_other ]",
    ], accent=TEAL, body_pt=11.2, title_pt=12.5)
    add_card(s9, 7.12, 3.06, 5.76, 1.85, "2. 分级加权代价与解耦双 Critic", [
        "• 高风险稀疏信号易被漏检 → CostHead 采用三级权重 BCE：",
        "  w(c) = 1.0 (c<0.2),  5.0 (0.2≤c<0.9),  15.0 (c≥0.9 碰撞)；",
        "• 回报 Critic 用 symlog 抗极值，代价 Critic 用 softplus 保证非负。",
    ], accent=AMBER, body_pt=11.2, title_pt=12.5)
    add_card(s9, 7.12, 5.07, 5.76, 1.88, "3. 稳定化拉格朗日优势与 PID 防振荡", [
        "• 分母 (1 + 0.35λ) 防止乘子增大时策略梯度尺度剧烈漂移；",
        "• 相比固定 λ 或纯积分乘子，PID-Lagrangian 快速响应违约并避免过冲；",
        "• E3 消融直接证实：固定 λ=1.0 致车速跌至 16.0 m/s（过度保守）。",
    ], accent=BLUE, body_pt=11.2, title_pt=12.5)

    # ==================== SLIDE 10: PROTOCOL & 4xH20 CLUSTER ====================
    s10 = prs.slides.add_slide(blank); set_slide_bg(s10, WHITE)
    add_header(s10, "先冻结预登记再上 4×H20 集群，实现 201 次训练零失败的严格公平对照", "09 实验设置", 10, TOTAL)
    add_card(s10, 0.45, 1.05, 6.05, 2.85, "公平性与防数据窥探纪律（docs/preregistration.md）", [
        "• 冻结版本：预登记于 Git 提交 d4d85a2，正式训练代码冻结于 b192873（哈希写入每个运行的 config.json）；",
        "• 公平调参（96 runs）：4 代表方法各 12 组随机超参 × 独立调参种子 {100, 101} × 60k 步，最优超参对称传递至无约束对照；",
        "• 独立配对评测：正式训练种子 {0..4}，最终测试共用固定 100 回合（1_000_000..1_000_099，500 回合/方法）；",
        "• 仅报告最终检查点：禁止事后挑最佳模型；采用 Holm-Bonferroni 校正，仅 p_holm < 0.05 称“显著”。",
    ], accent=NAVY, body_pt=11.8)
    add_card(s10, 6.78, 1.05, 6.10, 2.85, "4×H20-3e 集群高并发调度实绩", [
        "• 硬件：4 × NVIDIA H20-3e (140 GB/卡) + 80 核 Intel Xeon + 800 GB RAM；",
        "• 并发策略：单进程锁 1 CPU 线程，24 GPU Dreamer 槽位（6/卡）+ 48 CPU 无模型槽位并行混跑（LPT 长任务优先）；",
        "• 实际总耗时：Phase 4（88 min）+ Phase 5+6 统一训练池 105 runs（634 min）+ Phase 6 497 项评测（84 min）= 13.44 小时；",
        "• 完成率：201 / 201 训练任务、497 / 497 评测任务全部 0 失败完成。",
    ], accent=TEAL, body_pt=11.8)
    add_styled_table(
        s10, 0.45, 4.12, 12.43, 2.80,
        ["实验编号", "实验内容与覆盖范围", "对应问题", "实跑规模"],
        [
            ["E1", "2×2 主对比（8 学习方法 + 3 规则基线）+ PPO-Lag / RecPPO-Lag 500k 渐近续跑", "RQ1、RQ2", "40 (150k) + 10 (500k)"],
            ["E2", "5 种子线性风格探针（5 种表征 × 槽位驻留时长）+ 闭环行为指纹 + Oracle 缺口", "RQ3", "5 种子全量评测"],
            ["E3 / E4", "6 组组件消融（150k）；想象时域 H ∈ {3, 5, 10, 15, 25} + 5 种子开环 vs CV", "归因、RQ4", "25 (E3) + 20 (E4)"],
            ["E5 / E6 / E7", "激进比 0–90% / 噪声 / 突刹 OOD；护盾归因（含 KeepLane）；5k 专家预热 vs 纯 BC", "鲁棒、RQ5", "497 评测 + 10 (E7)"],
        ],
        col_widths=[1.6, 5.9, 2.1, 2.83], font_pt=11.2,
    )

    # ==================== SLIDE 11: E1 MAIN 2x2 ====================
    s11 = prs.slides.add_slide(blank); set_slide_bg(s11, WHITE)
    add_header(s11, "世界模型 + 拉格朗日约束显著降撞 16.0 个百分点，且是唯一达标学习方法", "10 主实验 E1", 11, TOTAL)
    add_picture_fit(s11, os.path.join(FIG_DIR, "fig03_e1_main_2x2_v2.png"), 0.35, 0.96, 12.63, 4.05)
    add_styled_table(
        s11, 0.45, 5.06, 12.43, 1.96,
        ["关键计划内两两比较（150k, N=5 种子）", "指标", "差值 [95% Bootstrap CI]", "p_raw", "p_holm", "统计结论"],
        [
            ["Safe-Dreamer vs Dreamer (w/o Lag)", "自车全责碰撞率 / 回报", "-16.0% [-22.4, -9.0]%  /  +8.71", "0.0066 / 0.0036", "0.033 / 0.018", "统计显著 (*SIG*)"],
            ["Safe-Dreamer vs RecurrentPPO-Lag", "训练累计碰撞 / 全责碰撞率", "-1,592 [-1,710, -1,463]  /  -26.2%", "<0.0001 / 0.0158", "<0.0001 / 0.063", "累计碰撞显著 (*SIG*)"],
            ["PPO-Lag vs PPO / RecPPO-Lag vs RecPPO", "自车全责碰撞率", "+2.6% [-5.0, +10.0]%  /  -2.4%", "0.565 / 0.770", "1.000 / 1.000", "无模型约束无显著增益"],
        ],
        col_widths=[3.45, 2.25, 2.80, 1.35, 1.25, 1.33], highlight_rows={0}, font_pt=10.5,
    )

    # ==================== SLIDE 12: E1 LEARNING CURVES & 500k ====================
    s12 = prs.slides.add_slide(blank); set_slide_bg(s12, WHITE)
    add_header(s12, "无模型基线续跑至 500k 步仍未追平 150k 本文方法，训练碰撞高 3.8–6.5 倍", "11 样本效率", 12, TOTAL)
    add_picture_fit(s12, os.path.join(FIG_DIR, "fig04_e1_learning_curves_v2.png"), 0.35, 0.98, 12.63, 4.58)
    add_card(s12, 0.45, 5.66, 4.00, 1.32, "早期收敛速度（50k 步）", [
        "• Safe-Dreamer 在 50k 步已降至 12.7% 碰撞（回报 15.1），同期 RecPPO-Lag 为 28.7%。",
    ], accent=TEAL, body_pt=11.5)
    add_card(s12, 4.68, 5.66, 4.00, 1.32, "500k 渐近续跑检验", [
        "• PPO-Lag 500k (26.6%, 13.24) 与 RecPPO-Lag 500k (35.6%, 11.96) 均未追上 150k 本文方法。",
    ], accent=BLUE, body_pt=11.5)
    add_card(s12, 8.91, 5.66, 3.97, 1.32, "在线训练碰撞代价", [
        "• 本文 150k 累计全责碰撞仅 1,049 次；无模型 500k 分别高达 3,972 与 6,831 次。",
    ], accent=RED, body_pt=11.5)

    # ==================== SLIDE 13: E2 INTENT INFERENCE ====================
    s13 = prs.slides.add_slide(blank); set_slide_bg(s13, WHITE)
    add_header(s13, "闭环换道对保守/激进后车具选择性，但线性风格可分性不等于闭环安全", "12 意图推断 E2", 13, TOTAL)
    add_picture_fit(s13, os.path.join(FIG_DIR, "fig05_e2_intent_inference_v2.png"), 0.35, 0.98, 12.63, 4.52)
    add_card(s13, 0.45, 5.62, 6.10, 1.36, "探针与 Oracle 缺口（对 H3 的客观评估）", [
        "• RSSM 探针（41.9%）仅温和高于单帧（40.1%）和随机 RSSM（37.9%），且不随观察时长单调上升；RecPPO-LSTM 探针更高（51.8%）但碰撞率 40.2%。",
        "• Oracle 相对本文差值无显著差异（+1.50 回报，p_holm = 1.0）。",
    ], accent=BLUE, body_pt=11.4)
    add_card(s13, 6.78, 5.62, 6.10, 1.36, "行为指纹与机制归因", [
        "• Safe-Dreamer 在保守后车前发起换道频率（3.7% / 6.2%）高于激进后车（2.7% / 3.2%），而 PPO-Lag 退化为 0.0% 换道；",
        "• 综合表明：本文核心优势主要来自实体关系建模与潜在想象解耦规划。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== SLIDE 14: E3 ABLATIONS ====================
    s14 = prs.slides.add_slide(blank); set_slide_bg(s14, WHITE)
    add_header(s14, "六个核心组件各司其职，PID 自适应避免固定乘子的过度保守陷阱", "13 组件消融 E3", 14, TOTAL)
    add_picture_fit(s14, os.path.join(FIG_DIR, "fig06_e3_ablations_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s14, 0.45, 5.64, 4.00, 1.34, "安全约束与代价学习", [
        "• 去掉 Lag：碰撞 14.0% → 30.0%，回报跌 8.70；",
        "• 去掉加权 / 风险采样：碰撞升至 26.4% / 26.0%。",
    ], accent=RED, body_pt=11.4)
    add_card(s14, 4.68, 5.64, 4.00, 1.34, "PID 自适应调节价值", [
        "• 固定 λ=1.0 虽将碰撞压至 6.8%，但车速骤降至 16.0 m/s、回报跌至 12.53（过度保守）。",
    ], accent=BLUE, body_pt=11.4)
    add_card(s14, 8.91, 5.64, 3.97, 1.34, "结构化多车表征", [
        "• 换 MLP：回报跌 5.41、碰撞升至 22.2%；",
        "• 去槽位跟踪：训练碰撞暴增 55%（1,628 次）。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== SLIDE 15: E4 HORIZON & MODEL BIAS ====================
    s15 = prs.slides.add_slide(blank); set_slide_bg(s15, WHITE)
    add_header(s15, "残差世界模型开环第 2–25 步均优于恒速基线，但过长时域 H=25 仍因复合误差违约", "14 想象时域 E4", 15, TOTAL)
    add_picture_fit(s15, os.path.join(FIG_DIR, "fig07_e4_horizon_and_openloop_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s15, 0.45, 5.64, 6.10, 1.34, "物理锚定残差世界模型精度（5 种子 × 200 序列）", [
        "• 单步残差先验 RMSE = 0.236 m vs 恒速 CV 0.752 m（降幅 68.6%）vs 直接解码器 8.830 m；代价头 AUROC = 0.9778；",
        "• 纯开环第 1 步 1.34 m 仍略高于 CV 0.84 m，第 2–25 步均低于 CV，但误差仍累积至 46.2 m。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s15, 6.78, 5.64, 6.10, 1.34, "闭环时域权衡（直接呼应课件第 39 / 48 页）", [
        "• H=3 过于短视（回报 12.97）；H=5 达安全最优点（碰撞 9.8%、代价 0.0127）；",
        "• H=25 虽表观回报最高（20.53），但策略钻长时域模型偏差空子，步代价 0.0586 > d=0.040 违约且方差剧增。",
    ], accent=RED, body_pt=11.4)

    # ==================== SLIDE 16: E5 OOD ====================
    s16 = prs.slides.add_slide(blank); set_slide_bg(s16, WHITE)
    add_header(s16, "规则基线在观测噪声下崩塌至 72% 碰撞，循环世界模型滤波保持稳健", "15 OOD 泛化 E5", 16, TOTAL)
    add_picture_fit(s16, os.path.join(FIG_DIR, "fig08_e5_ood_continuous_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s16, 0.45, 5.64, 4.00, 1.34, "激进车比例连续扫描", [
        "• 0%–80% 激进车下，本文方法始终为所有学习方法中全责碰撞率最低（11.2%–20.0%）。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s16, 4.68, 5.64, 4.00, 1.34, "观测噪声关键反转点", [
        "• 规则基线碰撞从 8% 飙升至 72%（回报 9.9）；本文 RSSM 滤波维持 45.2% 且回报 12.4 反超。",
    ], accent=RED, body_pt=11.4)
    add_card(s16, 8.91, 5.64, 3.97, 1.34, "未见突刹车与极端密度", [
        "• 8% 未见突刹下本文碰撞 18.8% 远低于 PPO-Lag (32.8%)；44 车极端拥堵超出零重训边界。",
    ], accent=BLUE, body_pt=11.4)

    # ==================== SLIDE 17: E6 SAFETY LAYERS ====================
    s17 = prs.slides.add_slide(blank); set_slide_bg(s17, WHITE)
    add_header(s17, "解析 TTC 护盾将本文碰撞压低至 3.0%，单模型想象拦截反而恶化安全", "16 安全层 E6", 17, TOTAL)
    add_picture_fit(s17, os.path.join(FIG_DIR, "fig09_e6_safety_layers_v2.png"), 0.35, 0.98, 12.63, 4.55)
    add_card(s17, 0.45, 5.64, 6.10, 1.34, "策略与解析护盾的互补归因", [
        "• Safe-Dreamer + RuleTTC 将全责碰撞压至 3.0%（std）与 3.6%（aggr70），回报升至 18.37 / 22.08；",
        "• 平凡 KeepLane + RuleTTC 仍高达 74%–91% 碰撞，证明护盾不能替代学习策略。",
    ], accent=TEAL, body_pt=11.4)
    add_card(s17, 6.78, 5.64, 6.10, 1.34, "重要负面发现：单模型想象拦截不可靠", [
        "• 单模型 5 步想象拦截使碰撞率从 14.0% 升至 23.2%（40 车下 50.0% → 60.2%），因反事实动作预测失真；",
        "• 且 RuleTTC 在本文干预率（33.1%）高于被动跟车的 PPO（13.8%），H5 第二条款被证伪。",
    ], accent=RED, body_pt=11.4)

    # ==================== SLIDE 18: E7 WARM-START (MAIN DECK) ====================
    s18 = prs.slides.add_slide(blank); set_slide_bg(s18, WHITE)
    add_header(s18, "同 150k 总预算下，5k 专家离线预热世界模型再将训练碰撞降低 14.7%", "17 专家预热 E7", 18, TOTAL)
    add_picture_fit(s18, os.path.join(FIG_DIR, "fig10_e7_warmstart_v2.png"), 0.35, 0.98, 12.63, 4.52)
    add_card(s18, 0.45, 5.64, 6.10, 1.34, "纯行为克隆的协变量偏移陷阱", [
        "• 仅用 5k 专家轨迹训练的 Pure BC (5k) 测试全责碰撞率高达 56.0%（回报仅 10.81）；",
        "• 原因：一旦出现轻微分布偏移即滑入专家未覆盖状态，缺少交互纠错能力。",
    ], accent=RED, body_pt=11.4)
    add_card(s18, 6.78, 5.64, 6.10, 1.34, "严格等预算（5k + 145k = 150k）热启动增益", [
        "• 用同一批 5k 专家轨迹离线预热世界模型与策略后再在线微调 145k 步；",
        "• 最终碰撞降至 12.4%、回报升至 17.21，训练期累计真实碰撞从 1,049 降至 895（-14.7%）。",
    ], accent=TEAL, body_pt=11.4)

    # ==================== SLIDE 19: SUCCESS & FAILURE CASE STUDIES (NEW) ====================
    s19 = prs.slides.add_slide(blank); set_slide_bg(s19, WHITE)
    add_header(s19, "微观轨迹剖析：成功超车避险 vs 连续变道时世界模型前瞻代价漏报", "18 案例剖析", 19, TOTAL)
    add_picture_fit(s19, os.path.join(FIG_DIR, "fig11_case_studies_v2.png"), 0.35, 0.96, 12.63, 4.58)
    add_card(s19, 0.45, 5.64, 6.10, 1.34, "典型成功案例（Seed 1000010，上行 A1–A4）", [
        "• 面对慢速保守车与邻道激进车交织，Safe-Dreamer 主动降速让行后抓准间隙安全完成 2 次变道（回报 27.1，零撞）；",
        "• 同场景下 Dreamer w/o Lag（30.0 s）与 RecPPO-Lag（25.0 s）均追尾撞车。",
    ], accent=TEAL, body_pt=11.3)
    add_card(s19, 6.78, 5.64, 6.10, 1.34, "典型失败案例（Seed 1000080，下行 B1–B4）", [
        "• t=20.0 s 连续第二次左变道：模型 1 步前瞻代价仅 0.003，实际 0.65（前一步对左变道预测还是 0.68）；",
        "• 代价头对当前状态识别并无滞后（0.79 vs 0.65）；同种子叠加 RuleTTC 恰在该步否决变道，全程无撞（R=27.6）。",
    ], accent=RED, body_pt=11.3)

    # ==================== SLIDE 20: EMBEDDED VIDEOS PART 1 ====================
    s20 = prs.slides.add_slide(blank); set_slide_bg(s20, WHITE)
    add_header(s20, "实录演示一：配对场景闭环对比与 15 步纯开环“想象 vs 现实”推演", "19 视频演示一", 20, TOTAL)
    vid1 = os.path.join(VID_DIR, "demo_comparison_v2.mp4")
    vid2 = os.path.join(VID_DIR, "imagination_vs_reality_v2.mp4")
    p1_png = extract_poster(vid1, os.path.join(REP_DIR, "_poster_vid1.png"), frame_idx=18)
    p2_png = extract_poster(vid2, os.path.join(REP_DIR, "_poster_vid2.png"), frame_idx=6)

    s20.shapes.add_movie(vid1, Inches(0.45), Inches(1.08), width=Inches(6.05), height=Inches(3.60), poster_frame_image=p1_png, mime_type="video/mp4")
    add_card(s20, 0.45, 4.86, 6.05, 2.08, "视频 1：配对测试种子（Seed 1000010）三方同步对比", [
        "• 上：Safe-Interactive Dreamer 识别风险并安全完成变道超车（全回合零撞）；",
        "• 中 / 下：Dreamer (w/o Lag) 与 RecurrentPPO-Lag 在完全相同交通流中均发生追尾；",
        "• 10 Hz 仿真逐帧渲染，20 fps 2 倍速播放（videos_v2/demo_comparison_v2.mp4）",
    ], accent=TEAL, body_pt=11.6)

    s20.shapes.add_movie(vid2, Inches(6.82), Inches(1.08), width=Inches(6.05), height=Inches(3.60), poster_frame_image=p2_png, mime_type="video/mp4")
    add_card(s20, 6.82, 4.86, 6.05, 2.08, "视频 2：15 步纯开环“想象 vs 现实”（零 teacher forcing）", [
        "• 黄色空心框（残差世界模型）紧贴绿色实车轨迹，明显优于橙色叉号（恒速 CV 基线）；",
        "• 底部实时曲线同步对比纯开环预测安全代价与真实安全代价轨迹；",
        "• 10 fps 实时播放（videos_v2/imagination_vs_reality_v2.mp4）",
    ], accent=BLUE, body_pt=11.6)

    # ==================== SLIDE 21: EMBEDDED VIDEOS PART 2 (NEW) ====================
    s21 = prs.slides.add_slide(blank); set_slide_bg(s21, WHITE)
    add_header(s21, "实录演示二：OOD 70% 激进交通下“约束世界模型 + 解析护盾”实战对比", "20 视频演示二", 21, TOTAL)
    vid3 = os.path.join(VID_DIR, "demo_ood_aggr70_shield_v2.mp4")
    p3_png = extract_poster(vid3, os.path.join(REP_DIR, "_poster_vid3.png"), frame_idx=16)

    s21.shapes.add_movie(vid3, Inches(0.45), Inches(1.08), width=Inches(8.25), height=Inches(3.62), poster_frame_image=p3_png, mime_type="video/mp4")
    add_card(s21, 8.92, 1.08, 3.96, 3.62, "高危 OOD 场景要点（Seed 1000018）", [
        "• 环境偏移：周围激进车比例从训练的 30% 跃升至 70%（零重训直接测试）；",
        "• 上栏（Safe-Dreamer + RuleTTC）：平稳避开高频阻挡车流，E6 统计全责碰撞仅 3.6%、回报 22.08；",
        "• 下栏（无模型 PPO）：在密集激进车群中失去安全间隙缓冲，最终发生碰撞；",
        "• 20 fps（2 倍速）；PDF 版不可播放，见 videos_v2/ 同名文件。",
    ], accent=TEAL, body_pt=11.4)
    add_styled_table(
        s21, 0.45, 4.92, 12.43, 2.02,
        ["交付视频文件（videos_v2/）", "分辨率与编码", "核心展示内容", "对应实验章节"],
        [
            ["demo_comparison_v2.mp4", "1232×726 · H.264 · 20 fps", "同测试种子 Seed 1000010：Safe-Dreamer vs Dreamer w/o Lag vs RecPPO-Lag", "E1 / 案例剖析"],
            ["imagination_vs_reality_v2.mp4", "1254×726 · H.264 · 10 fps", "15 步零输入纯开环残差世界模型预测 vs 恒速 CV vs 真实轨迹 + 代价曲线", "Gate G3 / E4"],
            ["demo_ood_aggr70_shield_v2.mp4", "1232×538 · H.264 · 20 fps", "70% 激进车 OOD 压力场景：Safe-Dreamer + RuleTTCShield vs PPO", "E5 / E6"],
        ],
        col_widths=[3.10, 2.25, 5.48, 1.60], highlight_rows={2}, font_pt=10.5,
    )

    # ==================== SLIDE 22: PERSONAL REFLECTION 1 (RL THEORY) (NEW) ====================
    s22 = prs.slides.add_slide(blank); set_slide_bg(s22, WHITE)
    add_header(s22, "个人学习思考一：从公式定理到实证现象的强化学习范式深化理解", "21 学习思考一", 22, TOTAL)
    add_card(s22, 0.45, 1.05, 6.08, 2.82, "1. 离策略值函数在高风险稀疏惩罚下的脆弱性", [
        "• DQN 虽有 -10.0 碰撞重罚，仍因 Q 值高估在 150k 步撞了 12,633 次（92.8%）；",
        "• 亲手复现了课堂所讲“函数逼近 + 自举 + 离策略”死亡三角在安全关键任务中的破坏力，理解了为何自动驾驶高层决策更依赖 Actor-Critic 与模型规划。",
    ], accent=RED, body_pt=11.8)
    add_card(s22, 6.80, 1.05, 6.08, 2.82, "2. 标量奖励塑形 vs 潜空间解耦双 Critic 的本质差异", [
        "• 原本直觉以为给 PPO/RecPPO 加上同预算 PID-Lag 也会降撞，但实测却无显著收益；",
        "• 复盘发现：动态乘子 λ 叠加在标量奖励上会导致单一 V(s) 目标非平稳、策略塌缩为保守跟车；而解耦 V_R / V_C 分别逼近平稳目标，才实现了“安全与回报双赢”。",
    ], accent=TEAL, body_pt=11.8)
    add_card(s22, 0.45, 4.08, 6.08, 2.85, "3. 想象时域 H 的偏差-方差权衡（印证课件 W8）", [
        "• 通过亲手扫出 H ∈ {3, 5, 10, 15, 25} 曲线，直观看到 H=3 短视、H=5 达安全拐点（9.8%）、H=25 虽表观回报最高（20.53）却违背代价预算（0.0586 > 0.040）；",
        "• 策略会自动寻找并放大世界模型远期的系统性误差——这是 Model-Based RL 的根本张力。",
    ], accent=BLUE, body_pt=11.8)
    add_card(s22, 6.80, 4.08, 6.08, 2.85, "4. 学习控制与经典解析控制的真实适用边界", [
        "• 洁净环境下规则基线 IDM+MOBIL 依然强势（8% 撞，29.3 回报），但加观测噪声后骤崩至 72% 碰撞；",
        "• 强化学习不是为了在理想仿真中“取代规则”，而是与循环滤波、解析护盾结合，在不确定感知退化下构筑更宽的鲁棒边界。",
    ], accent=NAVY, body_pt=11.8)

    # ==================== SLIDE 23: PERSONAL REFLECTION 2 (METHODOLOGY & ENGINEERING) (NEW) ====================
    s23 = prs.slides.add_slide(blank); set_slide_bg(s23, WHITE)
    add_header(s23, "个人学习思考二：从 v1 推倒重来、预登记门控与负面结果中收获科研方法论", "22 学习思考二", 23, TOTAL)
    add_card(s23, 0.45, 1.05, 6.08, 2.82, "1. 敢于推翻 v1 的“虚假好结果”是最大转折点", [
        "• v1 已有 25k 结果、报告和 PPT，但深挖发现激进车存在非物理自杀撞击且无公平无模型安全基线；",
        "• 果断封存 archive_v1/、重构三阶段物理与责任归因——如果仿真底座不可信，算法指标再漂亮也只是空中楼阁。",
    ], accent=TEAL, body_pt=11.8)
    add_card(s23, 6.80, 1.05, 6.08, 2.82, "2. 前置硬门控与预登记制度救回了大量无效算力", [
        "• Gate G3 首次仅用 10 分钟 30k 诊断就揪出直接解码器不敌恒速 CV 的致命量纲 bug（dx/100 平方 10⁻⁵）；",
        "• 若未设门控直接上 4×H20 跑完 201 次训练，将白白浪费十余小时集群算力；先诊断、再冻结、后规模化是最具性价比的研究习惯。",
    ], accent=BLUE, body_pt=11.8)
    add_card(s23, 0.45, 4.08, 6.08, 2.85, "3. 正视并深挖负面结果，反而成就了更有深度的结论", [
        "• 没有删掉或美化任何反预期数据：E6 单模型 ImagFilter 失效揭示了“无不确定性估计不可充当护盾”；",
        "• E2 探针打破了“线性可分=闭环安全”的误解；严守 Holm 校正纪律绝不将 p_holm=0.063 夸大为“显著”。",
    ], accent=AMBER, body_pt=11.8)
    add_card(s23, 6.80, 4.08, 6.08, 2.85, "4. 多卡算力工程与端到端质量闭环", [
        "• 在 4×H20-3e 集群中通过锁定单进程 CPU 线程数 + 24 GPU/48 CPU 混跑 + LPT 调度，13.44 小时零失败跑完 201 训 + 497 评；",
        "• Windows 渲染黑屏及时改写纯 Matplotlib 鸟瞰渲染器，建立“每张图、每帧视频人工复检”的交付标准。",
    ], accent=NAVY, body_pt=11.8)

    # ==================== SLIDE 24: LIMITATIONS & FUTURE WORK ====================
    s24 = prs.slides.add_slide(blank); set_slide_bg(s24, WHITE)
    add_header(s24, "客观正视洁净环境规则优势、仿真简化与统计功效等五项局限及改进路线", "23 局限与展望", 24, TOTAL)
    lims = [
        ("1. 洁净环境仍逊于解析规则基线", "无噪声下 IDM+MOBIL（回报 29.29，碰撞 8.0%）仍高于所有端到端学习方法；未来可引入解析引导残差策略融合两者长处。", RED),
        ("2. 2D 质点运动学与离散 3 类静态风格", "当前为 2D 运动学与 2 Hz 离散元动作，未建模连续转向控制、多车博弈及连续演化风格；后续可拓展至 CARLA / MetaDrive。", AMBER),
        ("3. 5 种子下的统计功效边界", "对 RecPPO-Lag 全责碰撞率均值差 -26.2% 且差值 CI 不含 0，但 5 重 Holm 校正后 p_holm=0.063；扩至 10 种子可提高功效。", BLUE),
        ("4. 无监督 RSSM 线性风格解耦有限", "E2 探针表明仅靠观测/代价重构难以自发形成高线性可分风格表征；后续可引入对比学习或辅助轨迹预测目标。", NAVY),
        ("5. 单模型想象拦截缺少认知不确定性门控", "E6 证实单模型反事实推演恶化安全；后续可引入多头集成不确定性估计，高方差时自动回退至解析 TTC 护盾。", TEAL),
    ]
    for i, (lt, lb, col) in enumerate(lims):
        add_card(s24, 0.45, 1.05 + i * 1.18, 12.43, 1.06, lt, [lb], accent=col, body_pt=11.8)

    # ==================== SLIDE 25: ACADEMIC INTEGRITY & AI DISCLOSURE (NEW) ====================
    s25 = prs.slides.add_slide(blank); set_slide_bg(s25, WHITE)
    add_header(s25, "开源协议遵守、数据可复现性与 AI 辅助工具使用透明声明", "24 学术诚信声明", 25, TOTAL)
    add_card(s25, 0.45, 1.08, 6.08, 5.82, "开源组件引用与复现承诺", [
        "• 底层依赖全部基于公开 MIT/BSD 许可开源库：Gymnasium、highway-env、PyTorch 2.7、Stable-Baselines3、sb3-contrib、NumPy、SciPy、Matplotlib、ImageIO；",
        "• 严格区分复用与自研：所有世界模型模块、Env v2 异质物理与责任归因、PID-Lagrangian 回调、评测分析与渲染脚本均独立实现于 src/ 与 scripts/；",
        "• 全链路可追溯与防篡改：",
        "  - 预登记文件：docs/preregistration.md（Git 提交 d4d85a2；正式代码 b192873）；",
        "  - 三道门控与决策日志：docs/gates.md、docs/decisions.md；",
        "  - 650 份原始训练/评测 JSON/JSONL 与 6 份 seed0 最终模型权重完整随项目留存；",
        "  - v1 预实验原始成果完整归档于 archive_v1/，未做任何隐藏或事后删改。",
    ], accent=NAVY, body_pt=11.8)
    add_card(s25, 6.80, 1.08, 6.08, 5.82, "AI 辅助工具使用范围与人工核验声明（作业要求 §5）", [
        "• 本项目在开发与撰写过程中，合理使用了 AI 编程助手（Antigravity / LLM）用于：",
        "  1. 多卡集群任务并发调度脚本、Matplotlib 批量绘图与视频渲染模板的工程脚手架加速；",
        "  2. 排查 PyTorch 残差量纲 bug、Windows 无头渲染黑屏等底层技术问题；",
        "  3. 报告与汇报稿的文字润色、排版自动化与措辞自查。",
        "• 本人全权负责并亲自核验了所有核心研究内容：",
        "  - 选题动机、CMDP 形式化建模、v1→v2 批判复盘与 E1–E7 实验设计；",
        "  - 4×H20 集群真实运行全部 201 次训练与 497 项评测，逐项核对 JSON 原始指标与统计检验结果，杜绝任何虚构数据或过度宣称。",
    ], accent=TEAL, body_pt=11.8)

    # ==================== SLIDE 26: CONCLUSION & REFERENCES ====================
    s26 = prs.slides.add_slide(blank); set_slide_bg(s26, WHITE)
    add_header(s26, "总结：潜在世界模型解耦约束规划有效降低试错风险并揭示清晰工程边界", "25 总结与文献", 26, TOTAL)
    add_card(s26, 0.45, 1.08, 6.25, 5.85, "四项核心结论", [
        "1. 150k 步预算下，Safe-Interactive Dreamer 取得所有非 Oracle 学习方法中最高回报（16.76）、最低全责碰撞率（14.0%）与最低训练碰撞（1,049），是唯一满足代价预算 d=0.040 的学习方法；无模型基线续跑至 500k 步仍未追平。",
        "2. 2×2 因子化实验证明 PID-Lagrangian 在世界模型解耦双 Critic 下显著降撞 16.0%（p_holm=0.033）且回报提升 +8.71（p_holm=0.018），而在无模型标量塑形下未能生效。",
        "3. 物理锚定残差世界模型将单步预测误差压低至 0.236 m（较 CV 降 68.6%），但闭环安全最优点在 H=5（9.8%），H=25 因多步复合误差违背安全预算；案例剖析显示罕见连续变道下的前瞻代价预测仍可能漏报。",
        "4. 噪声鲁棒性与安全层归因表明：学习世界模型在高噪声下反超脆弱的规则基线；工程落地需“约束世界模型策略 + 解析运动学护盾（3.0% 碰撞）”分层协同，切忌将单模型想象拦截视为安全保证。",
    ], accent=TEAL, body_pt=11.8)
    add_card(s26, 6.95, 1.08, 5.93, 5.85, "主要参考文献", [
        "[1] Hafner et al. Mastering Diverse Domains through World Models (DreamerV3). arXiv:2301.04104, 2023.",
        "[2] Huang et al. SafeDreamer: Safe Reinforcement Learning with World Models. ICLR 2024.",
        "[3] Stooke, Achiam & Abbeel. Responsive Safety in RL by PID Lagrangian Methods. ICML 2020.",
        "[4] Leurent & Mercat. Social Attention for Autonomous Decision-Making in Dense Traffic. NeurIPS ML4AD, 2019.",
        "[5] Goodall & Belardinelli. Approximate Shielding of Atari Agents for Safe Exploration. AAMAS 2023.",
        "[6] Schulman et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.",
        "[7] Mnih et al. Human-level Control through Deep RL (DQN). Nature, 2015.",
        "[8] Treiber et al. Congested Traffic States & IDM. Phys. Rev. E, 2000.",
        "[9] Kesting et al. General Lane-Changing Model MOBIL. Transp. Res. Rec., 2007.",
        "[10] Leurent. An Environment for Autonomous Driving Decision-Making (highway-env). GitHub, 2018.",
    ], accent=NAVY, body_pt=10.6)

    # ==================== SLIDE 27 (BACKUP): PHASE 4 TUNING & COMPLETE E1 TABLE ====================
    s27 = prs.slides.add_slide(blank); set_slide_bg(s27, WHITE)
    add_header(s27, "【答辩备用页】Phase 4 公平调参最优配置（96 runs）与 E1 完整数值表", "备用页 · 调参", 27, TOTAL)
    add_styled_table(
        s27, 0.45, 1.05, 12.43, 2.35,
        ["代表方法（12 配置 × 2 种子 × 60k）", "选中配置", "达标配置数", "验证集回报 / 全责碰撞", "选中核心超参数摘要"],
        [
            ["Safe-Interactive Dreamer", "cfg06", "3 / 12", "17.70  /  16.0%", "wm_lr=1.5e-4, actor_lr=5e-5, critic_lr=2e-4, cost_w=5.0, kp=0.45, ki=0.006, lam_max=2.5"],
            ["PPO-Lag (对称传给 PPO)", "cfg11", "3 / 12", "16.26  /  15.0%", "lr=1.82e-4, n_steps=512, bs=128, ent=2.75e-3, kp=0.35, ki=0.06, lam_max=5.0"],
            ["RecurrentPPO-Lag (传给 RecPPO)", "cfg01", "1 / 12", "15.11  /  14.0%", "lr=1.66e-4, n_steps=1024, bs=64, lstm=256, ent=3.93e-3, kp=0.20, ki=0.06, lam_max=12.0"],
            ["DQN", "cfg00", "0 / 12", "4.36  /  84.0%", "lr=1e-4, buffer=80k, bs=128, target_upd=1000, train_freq=4"],
        ],
        col_widths=[2.90, 0.95, 1.05, 1.95, 5.58], highlight_rows={0}, font_pt=10.5,
    )
    add_styled_table(
        s27, 0.45, 3.60, 12.43, 3.35,
        ["E1 完整方法列表（500 配对测试回合）", "回报 Mean [95% CI]", "IQM", "车速 (m/s)", "全责碰撞率 [95% CI]", "步代价", "训练碰撞"],
        [
            ["IDM+MOBIL (Same-Obs 规则)", "29.29 (确定性)", "—", "22.77", "8.0%", "0.0196", "—"],
            ["Safe-Interactive Dreamer (150k)", "16.76 [14.23, 19.93]", "15.88", "18.36", "14.0% [11.0, 16.8]%", "0.0333", "1,049"],
            ["Safe-Dreamer Oracle (150k)", "18.26 [16.86, 19.75]", "18.09", "19.13", "13.4% [9.0, 20.4]%", "0.0463", "1,037"],
            ["Dreamer w/o Lag (150k)", "8.06 [5.79, 10.02]", "8.51", "17.10", "30.0% [24.2, 35.8]%", "0.0922", "1,502"],
            ["PPO / PPO-Lag (150k)", "13.86 / 13.65", "13.87 / 13.55", "18.25 / 18.64", "26.2% / 28.8%", "0.053 / 0.061", "1,573 / 1,599"],
            ["PPO-Lag / RecPPO-Lag (500k)", "13.24 / 11.96", "13.02 / 12.20", "18.14 / 18.80", "26.6% / 35.6%", "0.051 / 0.100", "3,972 / 6,831"],
            ["RecPPO / RecPPO-Lag (150k)", "12.73 / 12.54", "13.20 / 12.69", "19.61 / 19.43", "42.6% / 40.2%", "0.088 / 0.085", "2,581 / 2,641"],
            ["DQN (150k)", "1.31 [-0.80, 4.06]", "0.50", "26.07", "92.8% [88.6, 96.0]%", "0.3011", "12,633"],
        ],
        col_widths=[3.15, 2.30, 1.35, 1.30, 2.05, 1.15, 1.13], highlight_rows={1}, font_pt=10.2,
    )

    out_pptx = os.path.join(REP_DIR, "作业三_PPT_2452628_倪绍鑫.pptx")
    prs.save(out_pptx)

    # Clean up temporary poster PNGs immediately after embedding
    for p_tmp in [p1_png, p2_png, p3_png]:
        if os.path.exists(p_tmp):
            os.remove(p_tmp)

    # Built-in wording audit across all slide texts
    all_text = []
    for si, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.has_text_frame:
                all_text.append((si, sh.text_frame.text))
            if sh.has_table:
                for row in sh.table.rows:
                    for c in row.cells:
                        all_text.append((si, c.text))
    forb = ["无可辩驳", "断崖式", "全面超越", "黄金", "深刻", "诚实", "P0", "P1", "P2"]
    hits = []
    for w in forb:
        for si, t in all_text:
            if re.search(rf"\b{w}\b" if w.startswith("P") else re.escape(w), t):
                hits.append((w, si, t[:70]))
    print(f"Saved 27-slide PPT v2: {out_pptx} | Forbidden hits: {len(hits)}", flush=True)
    for h in hits:
        print("  HIT:", h)


if __name__ == "__main__":
    main()
