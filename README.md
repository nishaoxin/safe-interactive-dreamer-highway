# 面向异质交互交通的风险感知潜在世界模型高速换道决策研究（Project v2）

> 同济大学《机器人智能控制》（篇章三 · 强化学习项目实践 · 个人作业 3）　作者：倪绍鑫（学号 2452628）  
> 全部 v1 预实验代码、结果与报告均原样归档于 `archive_v1/`；本目录为基于 **4×NVIDIA H20-3e** 集群完成全部 **201 次训练 + 497 项并行评测（0 失败）** 的 **v2 完整交付版本**。

---

## 一、Canvas 最终交付清单（对照作业要求“项目报告 + 汇报 PPT + 代码/配置与演示视频”）

> **直接提交的文件统一放在 [`交付_Canvas/`](交付_Canvas/)**：报告 PDF、PPT（PPTX + PDF）、`演示视频/`（8 段 MP4）、`作业三_代码_2452628_倪绍鑫.zip`（`src/`、`scripts/`、`docs/`、依赖与本 README）以及 `交付说明.md`。该目录由 `python scripts/package_deliverables.py` 从下表各源文件复制生成，重新生成报告 / PPT / 视频后需再运行一次。

| 类别 | 路径 | 说明 |
|---|---|---|
| **研究报告（PDF 终稿）** | [report_v2/作业三_报告_2452628_倪绍鑫.pdf](report_v2/作业三_报告_2452628_倪绍鑫.pdf) | **21 页**（2.4 MB），封面已填姓名、学号；含 11 章全文、约束 POMDP 建模、算法流程、参数表、开源与自研边界表、E1–E7 结果与统计检验、成功/失败案例剖析、个人学习体会、学术诚信与 AI 工具使用说明，以及正文引用的 12 张中文图（公式以图片形式排版） |
| **研究报告（Word 可编辑版）** | [report_v2/作业三_报告_2452628_倪绍鑫.docx](report_v2/作业三_报告_2452628_倪绍鑫.docx) | 与 PDF 同源的 Word 文件（2.98 MB），PDF 由其经 Word 直接导出 |
| **研究报告（Markdown 源稿）** | [report_v2/研究报告_v2.md](report_v2/研究报告_v2.md) | 报告源稿（约 3.7 万字符，其中汉字约 1.2 万），便于版本管理与查阅 |
| **汇报展示（PPTX 终稿）** | [report_v2/作业三_PPT_2452628_倪绍鑫.pptx](report_v2/作业三_PPT_2452628_倪绍鑫.pptx) | **28 页**（7.8 MB），第 20–23 页直接内嵌全部 8 段 H.264 演示视频（每页 2 段） |
| **汇报展示（PDF 备份）** | [report_v2/作业三_PPT_2452628_倪绍鑫.pdf](report_v2/作业三_PPT_2452628_倪绍鑫.pdf) | 28 页 PDF 备份（4.9 MB）；PDF 中视频不可播放，视频页已注明对应文件名 |
| **源代码（本人实现）** | `src/`、`scripts/` | `src/env/`（三阶段异质交互环境、持久槽位、稠密代价与责任归因、规则基线与 `RuleTTCShield`）、`src/world_model/`（RSSM、物理锚定残差头、Safe-Interactive Dreamer、训练器）、`src/baselines/`（SB3 PID-Lagrangian 包装）、`src/utils/`（统计）；`scripts/` 为门控、调度、评测、统计、绘图、视频、报告/PPT 生成脚本，运行说明见下文第三节 |
| **配置、依赖与日志** | `results_v2/**/config.json`、`results_v2/tuning/`、`requirements_server.txt`、`logs/master_v2_latest.log` | 每次运行的完整超参数与 `git_commit` 字段；调参搜索空间与选中配置；4×H20 集群包版本快照；13.44 小时零失败运行主日志 |
| **演示视频（8 段）** | `videos_v2/*.mp4` | 按 10 Hz 仿真逐帧渲染的 Matplotlib 鸟瞰视频（中文标注，闭环视频 20 fps 2 倍速）：① `demo_comparison_v2` 三种方法同场景对比；② `imagination_vs_reality_v2` 15 步纯开环想象 vs 恒速外推 vs 现实（实时）；③ `demo_ood_aggr70_shield_v2` 70% 激进车护盾对比；④ `demo_failure_shield_v2` 失败案例与护盾反事实；⑤ `demo_risk_awareness_v2` 实时风险感知曲线；⑥ `demo_noise_robustness_v2` 强噪声下本文 vs 规则；⑦ `demo_vs_ppolag_v2` 本文 vs PPO-Lag；⑧ `demo_dense_shield_v2` 高密度车流护盾对比 |
| **典型案例剖析图与数据** | `figures_v2/fig11_case_studies_v2.png`、`results_v2/case_studies_v2.json` | 典型成功案例（Seed 1000010）与失败案例（Seed 1000080）逐帧剖析；失败案例按时间对齐比较“世界模型 1 步前瞻代价预测”与真实代价，并附同种子叠加 `RuleTTCShield` 的反事实回放 |
| **论文图表（12 张 + 1 张辅助）** | `figures_v2/` | `fig01`–`fig11` + `fig_gate_g3_wm_diag.png` 为报告正文引用的 12 张图（Okabe-Ito 色盲友好配色、95% 分层 Bootstrap CI）；`fig_gate_g1_env_voi.png` 为 Gate G1 阶段的早期辅助图，正文使用其终版 `fig02` |
| **门控与预登记文档** | `docs/gates.md`、`docs/preregistration.md`、`docs/decisions.md` | 预登记文档冻结于服务器端 Git 提交 `d4d85a2`，正式训练代码冻结于 `b192873`（交付包不含 `.git` 历史，可通过各运行目录 `config.json` 的 `git_commit` 字段核对）；共享安全代价预算 `d = 0.040`、固定配对测试种子 `1_000_000..1_000_099` 及 5 项预登记假设 H1–H5 |
| **原始数据与权重** | `results_v2/` | 650 个原始 JSON/JSONL 文件（Phase 4 调参、E1/E1_500k/E3/E4/E7 训练记录、Phase 6 评测 JSON、`summary_stats.json`、`case_studies_v2.json` 等）及 6 个 `seed0` 最终模型权重（`results_v2/E1/{safe_dreamer,safe_dreamer_oracle,dreamer_wo_lag,ppo,ppo_lag,recurrent_ppo_lag}/seed0/ckpt/`） |
| **v1 预实验归档** | `archive_v1/` | v1 原始代码、数据、图表、视频与报告（只读完整保留，约 227 MB，**提交 Canvas 时无需打包**） |

---

## 二、核心实验发现摘要（150k 步，5 种子 × 100 配对回合，最终检查点）

- **Gate G1–G3 全部通过**：三阶段交互环境彻底消除 v1 自杀撞击漏洞，`Style-Aware` 在 `22.49 m/s` 下实现 `0.0%` 自车全责碰撞（严格帕累托支配 `Style-Agnostic`）；物理锚定逐槽位残差世界模型单步先验误差 **`0.236 m`** vs 恒速 CV 基线 **`0.752 m`**（降幅 **68.6%**；Gate G3 的 30k 诊断阶段为 `0.266 m` vs `0.691 m`，降幅 61.5%），代价头 `AUROC = 0.9778`。纯开环连续想象时，第 1 步误差（`1.34 m`）仍略高于 CV（`0.84 m`），从第 2 步起至第 25 步全程低于 CV。
- **E1 主对比（2×2 + 500k 续跑）**：`Safe-Interactive Dreamer` 取得全部非 Oracle 学习方法中最高回报（**`16.76 [14.23, 19.93]`**，IQM `15.88`）、最低全责碰撞率（**`14.0% [11.0, 16.8]%`**）与最低在线训练碰撞（**`1,049`** 次），是唯一满足 `d = 0.040` 预算（`0.0333`）的学习方法；无模型 `PPO-Lag` / `RecPPO-Lag` 续跑至 **500k 步**仍未追平（碰撞 `26.6% / 35.6%`，训练碰撞 `3,972 / 6,831`）。
- **Holm-Bonferroni 校正检验**：在世界模型框架下，PID-Lagrangian **统计显著**降低碰撞率 `-16.0%`（`p_holm = 0.0331`）并提升回报 `+8.71`（`p_holm = 0.0181`）；相对 `RecPPO-Lag`，训练累计碰撞**统计显著**减少 `1,592` 次（`p_holm < 0.0001`）；而在无模型框架下，标量奖励塑形 `PPO-Lag` / `RecPPO-Lag` 未产生显著安全收益。
- **典型案例剖析与关键边界**：失败案例 `Seed 1000080` 中，策略在 `t = 20.0 s` 连续第二次左变道，世界模型对该动作的 1 步前瞻代价预测仅 `0.003`，而真实代价为 `0.65`（前一步它对左变道的预测还是 `0.68`）；代价头对当前状态的识别并无滞后（`0.79` vs 真实 `0.65`），失效在于对罕见动作后果的反事实预测。同种子叠加解析 `RuleTTCShield` 恰在该步否决变道，回合全程无撞（回报 `27.6`），与 E6 中护盾将碰撞率从 `14.0%` 降至 **`3.0%`**（`aggr70: 3.6%`）、单模型想象拦截反而恶化（`14.0% → 23.2%`）的统计结果方向一致。此外，过长时域 `H = 25` 违约（`cost = 0.0586 > 0.040`，`H = 5` 为 `9.8%` 安全拐点），传感器噪声下循环世界模型反超规则基线（`45.2%` vs `72.0%` 碰撞）。

---

## 三、完整复现指南

### 1. 服务器端训练与评测复现（4 × NVIDIA H20-3e + 80 核 Xeon）
```bash
# 1) 创建环境（复用系统 PyTorch 2.7 + CUDA 12.8）
python3 -m venv --system-site-packages ./ENV
./ENV/bin/pip install -r requirements_server.txt

# 2) 运行前置三道硬门控（G1 环境与 VoI / G2 跨平台一致性 / G3 世界模型开环诊断）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./ENV/bin/python -u scripts/gate_g1_env_voi.py
./ENV/bin/python -u scripts/gate_g2_parity.py
CUDA_VISIBLE_DEVICES=0 ./ENV/bin/python -u scripts/gate_g3_wm_diag.py

# 3) 脱离 SSH 后台全自主运行 Phase 4 调参 -> Phase 5+6 统一训练池 -> Phase 6 全量评测（约 13.5 小时）
bash scripts/launch_remote_v2.sh 0.040 0.090
bash scripts/check_remote_v2.sh
```

### 2. 本地统计分析、图表、视频、报告与 PPT 复现
```powershell
python scripts/analyze_v2_results.py      # 计算 95% Bootstrap CI、IQM、Welch t + Holm 校正
python scripts/generate_figures_v2.py     # 生成 figures_v2/ 下 fig01–fig10
python scripts/generate_case_study_fig.py # 生成典型成功/失败案例剖析 fig11 与 case_studies_v2.json
python scripts/render_videos_v2.py        # 按 10 Hz 仿真逐帧渲染 videos_v2/ 下全部 8 段 H.264 演示 MP4
python scripts/build_report_docx_v2.py    # 将研究报告_v2.md 编译为排版规范的 Word 报告
python scripts/build_ppt_v2.py            # 生成内嵌全部 8 段视频的 28 页 PPT
# PDF：在 Word / PowerPoint 中打开生成的 .docx / .pptx 后“另存为 PDF”即可
python scripts/package_deliverables.py    # 把需提交的文件汇总复制到 交付_Canvas/
```
