"""Collect everything to submit on Canvas into `交付_Canvas/` (copies; sources stay where they are).

Contents (per assignment §4: 报告 PDF + 汇报 PPT(PPTX/PDF) + 代码/配置与演示视频):
- 作业三_报告_<学号>_<姓名>.pdf
- 作业三_PPT_<学号>_<姓名>.pptx / .pdf
- 演示视频/ (8 MP4)
- 代码/作业三_代码_<学号>_<姓名>.zip  (src/, scripts/, docs/, requirements_server.txt, README.md)
- 代码/GitHub仓库链接.txt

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
VIDEOS = [
    "demo_comparison_v2.mp4", "imagination_vs_reality_v2.mp4", "demo_ood_aggr70_shield_v2.mp4",
    "demo_failure_shield_v2.mp4", "demo_risk_awareness_v2.mp4", "demo_noise_robustness_v2.mp4",
    "demo_vs_ppolag_v2.mp4", "demo_dense_shield_v2.mp4",
]
CODE_DIRS = ["src", "scripts", "docs"]
CODE_FILES = ["requirements_server.txt", "README.md"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}

REPO_URL = "https://github.com/nishaoxin/safe-interactive-dreamer-highway"
LINK_NOTE = f"""本项目开源代码与完整实验数据仓库（GitHub Public）：
{REPO_URL}

仓库中包含全部源代码、配置、原始实验数据（results_v2/）与 seed0 最终模型权重，可直接克隆查阅与复现。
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
        # Office lock files (~$*.pptx) exist while a deliverable is open; leave them alone
        shutil.rmtree(OUT, onexc=lambda fn, path, exc: None if os.path.basename(path).startswith("~$") else (_ for _ in ()).throw(exc))
    os.makedirs(os.path.join(OUT, "演示视频"), exist_ok=True)
    for src, dst in FILES:
        try:
            shutil.copy2(os.path.join(ROOT, src), os.path.join(OUT, dst))
        except PermissionError:
            raise SystemExit(f"{dst} is open in another program (e.g. PowerPoint); close it and re-run.")
    for v in VIDEOS:
        shutil.copy2(os.path.join(ROOT, "videos_v2", v), os.path.join(OUT, "演示视频", v))
    code_dir = os.path.join(OUT, "代码")
    os.makedirs(code_dir, exist_ok=True)
    n = _zip_code(os.path.join(code_dir, f"作业三_代码_{SID}_{NAME}.zip"))
    with open(os.path.join(code_dir, "GitHub仓库链接.txt"), "w", encoding="utf-8") as f:
        f.write(LINK_NOTE)
    print(f"Packaged deliverables into {OUT} (code zip: {n} files)")


if __name__ == "__main__":
    main()
