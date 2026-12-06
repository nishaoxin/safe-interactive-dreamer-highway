"""Collect everything to submit on Canvas into `交付_Canvas/` (copies; sources stay where they are).

Contents (per assignment §4: 报告 PDF + 汇报 PPT(PPTX/PDF) + 代码/配置与演示视频 + 运行说明):
- 作业三_报告_<学号>_<姓名>.pdf
- 作业三_PPT_<学号>_<姓名>.pptx / .pdf
- 演示视频/ (3 MP4)
- 作业三_代码_<学号>_<姓名>.zip  (src/, scripts/, docs/, requirements_server.txt, README.md)
- 交付说明.md

Re-run after rebuilding the report / PPT / videos so the folder stays in sync:
    python scripts/package_deliverables.py
"""

from __future__ import annotations

import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SID, NAME = "2452628", "倪绍鑫"
OUT = os.path.join(ROOT, "交付_Canvas")

FILES = [
    (os.path.join("report_v2", f"作业三_报告_{SID}_{NAME}.pdf"), f"作业三_报告_{SID}_{NAME}.pdf"),
    (os.path.join("report_v2", f"作业三_PPT_{SID}_{NAME}.pptx"), f"作业三_PPT_{SID}_{NAME}.pptx"),
    (os.path.join("report_v2", f"作业三_PPT_{SID}_{NAME}.pdf"), f"作业三_PPT_{SID}_{NAME}.pdf"),
]
VIDEOS = ["demo_comparison_v2.mp4", "imagination_vs_reality_v2.mp4", "demo_ood_aggr70_shield_v2.mp4"]
CODE_DIRS = ["src", "scripts", "docs"]
CODE_FILES = ["requirements_server.txt", "README.md"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}

NOTE = f"""# 作业三交付说明（{NAME}，学号 {SID}）

| 文件 | 内容 |
|---|---|
| `作业三_报告_{SID}_{NAME}.pdf` | 项目报告（28 页） |
| `作业三_PPT_{SID}_{NAME}.pptx` | 汇报 PPT（27 页，第 20、21 页内嵌 3 段演示视频） |
| `作业三_PPT_{SID}_{NAME}.pdf` | 汇报 PPT 的 PDF 备份（视频页不可播放，见 `演示视频/`） |
| `演示视频/` | `demo_comparison_v2.mp4`（Seed 1000010 三方闭环对比，2 倍速）、`imagination_vs_reality_v2.mp4`（15 步纯开环想象 vs 恒速 CV vs 现实，实时）、`demo_ood_aggr70_shield_v2.mp4`（70% 激进车 OOD 护盾对比，2 倍速） |
| `作业三_代码_{SID}_{NAME}.zip` | 源代码与配置：`src/`（环境、世界模型、基线、统计）、`scripts/`（门控、调度、评测、绘图、视频、报告/PPT 生成）、`docs/`（预登记、门控、决策记录）、`requirements_server.txt`；运行说明见压缩包内 `README.md` 第三节 |

原始实验数据（`results_v2/`，约 54 MB，含 650 个 JSON/JSONL 与 6 个 seed0 权重）与 v1 归档（`archive_v1/`）保留在项目目录中，如需可另行提供。
"""


def _zip_code(zip_path: str) -> int:
    n = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d in CODE_DIRS:
            for base, dirs, files in os.walk(os.path.join(ROOT, d)):
                dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
                for fn in files:
                    if fn.endswith((".pyc", ".pyo")):
                        continue
                    full = os.path.join(base, fn)
                    zf.write(full, os.path.relpath(full, ROOT)); n += 1
        for fn in CODE_FILES:
            zf.write(os.path.join(ROOT, fn), fn); n += 1
    return n


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "演示视频"))
    for src, dst in FILES:
        shutil.copy2(os.path.join(ROOT, src), os.path.join(OUT, dst))
    for v in VIDEOS:
        shutil.copy2(os.path.join(ROOT, "videos_v2", v), os.path.join(OUT, "演示视频", v))
    n = _zip_code(os.path.join(OUT, f"作业三_代码_{SID}_{NAME}.zip"))
    with open(os.path.join(OUT, "交付说明.md"), "w", encoding="utf-8") as f:
        f.write(NOTE)
    print(f"Packaged deliverables into {OUT} (code zip: {n} files)")


if __name__ == "__main__":
    main()
