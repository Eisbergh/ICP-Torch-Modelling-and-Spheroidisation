"""
Regenerate every figure of the revised paper and the response letter from the stored results,
then copy them with their paper numbers to outputs/paper_figures/ (PDF + SVG + 600 dpi PNG).

Nothing here re-runs the plasma or particle solvers: the figures are drawn from data/.
Run time is about one minute.

Usage:  python scripts/make_all_figures.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

STEPS = [
    ["scripts/figures/make_schematic_and_mesh_figures.py"],
    ["scripts/figures/make_paper_figures.py"],
    ["scripts/validation/centreline_validation.py"],
    ["scripts/validation/em_benchmarks.py"],
    ["scripts/mesh/mesh_study_analysis.py"],
    ["scripts/plasma/compare_submitted_corrected.py"],
    ["scripts/particles/analyse_particles.py"],
]

# paper number -> file stem in outputs/figures
NUMBERING = {
    "Fig01": "fig_schematic", "Fig02": "fig_5kW_reference", "Fig03": "validation_centreline_paper",
    "Fig04": "fig_power_trends", "Fig05": "fig_power_series_T_U", "Fig06": "fig_power_series_profiles",
    "Fig07": "fig_trajectories", "Fig08": "fig_fates_vs_power", "Fig09": "fig_failure_modes",
    "Fig10": "fig_envelopes", "Fig11": "fig_carrier_5kW_uz_T", "Fig12": "fig_carrier_recovery",
    "FigA1": "figA_E_bernardi", "FigA2": "figA_H_bernardi", "FigA3": "figA_skin_depth",
    "FigB1": "fig_mesh", "FigB2": "fig_mesh_profiles",
    "Letter_FigR1": "validation_centreline_letter",
    "Letter_FigR2": "old_vs_new_trends",
    "Letter_FigR3": "../particle_analysis/fates_vs_power_old_new",
}

env = dict(os.environ, MPLBACKEND="Agg")
for step in STEPS:
    print(f"--- {' '.join(step)}")
    subprocess.run([sys.executable, *step], check=True, env=env, stdout=subprocess.DEVNULL)

dest = ROOT / "outputs" / "paper_figures"
dest.mkdir(parents=True, exist_ok=True)
for number, stem in NUMBERING.items():
    for ext in ("pdf", "svg", "png"):
        src = ROOT / "outputs" / "figures" / f"{stem}.{ext}"
        shutil.copy2(src, dest / f"{number}_{Path(stem).name}.{ext}")
print(f"{len(NUMBERING)} figures -> {dest.relative_to(ROOT)}")
