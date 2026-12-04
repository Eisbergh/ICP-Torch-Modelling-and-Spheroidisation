"""
Mesh-independence study at 5 kW (Appendix B, table B1 and figure B2).

Reads the four grid solutions (coil current fixed at 151 A, 1 slpm carrier gas):
    data/mesh_study/mesh_coarse_88x39.npz      coarse   (converged)
    data/plasma_states/P05_Q1.npz              production grid (converged)
    data/mesh_study/mesh_fine_178x76.npz       fine     (stationary, last checkpoint)
    data/mesh_study/mesh_finest_253x108.npz    finest   (still oscillating slowly, last checkpoint)

and writes
    data/mesh_study/mesh_table.csv                    table B1
    outputs/figures/fig_mesh_profiles.{pdf,svg,png}   figure B2

How the numbers in table B1 are formed
    * coarse and production grids: the converged state.
    * fine grid: P, T_max and U_max averaged over the last 8000 pseudo-time steps of the run history.
    * finest grid: min-max range of P, T_max and U_max over the last 32 000 pseudo-time steps,
      because this run had not become stationary in the time available.
    * minimum centreline velocity and stagnation point: from the stored (final) state of every grid.

The grids were run with  ICP_MESH=Quatre|Original|Double python scripts/plasma/run_plasma.py ...
(see docs/reproducing_the_paper.md).

Usage:  python scripts/mesh/mesh_study_analysis.py
"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _os.chdir(_ROOT)

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Post_Process.plot_rev2 import load_state

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})

# (label, file, folder, how the integral quantities are taken, window in pseudo-time steps)
MESH = [("Coarse", "mesh_coarse_88x39", "data/mesh_study", "state", 0),
        ("Production", "P05_Q1", "data/plasma_states", "state", 0),
        ("Fine", "mesh_fine_178x76", "data/mesh_study", "mean", 8000),
        ("Finest", "mesh_finest_253x108", "data/mesh_study", "range", 32000)]
OUT_FIG = "outputs/figures"


def stagnation_mm(z, axis_u):
    """First point downstream of the injector exit (z > 50 mm) where the centreline velocity turns negative."""
    m = z > 0.05
    neg = axis_u[m] < 0
    return float(z[m][neg][0] * 1e3) if neg.any() else np.nan


rows, states = [], []
for label, name, folder, mode, window in MESH:
    path = os.path.join(folder, name + ".npz")
    s = load_state(path)
    raw = np.load(path)
    P_state = float(np.sum(raw["P"] * raw["volume"]) / 1e3)
    states.append((label, s))
    row = dict(mesh=label, cells=s["T"].size, Nz=s["T"].shape[0], Nr=s["T"].shape[1], taken_from=mode,
               P_kW=P_state, T_max=float(np.nanmax(s["T"])), U_max=float(np.nanmax(s["uz"])))
    if mode != "state":
        H = pd.read_csv(os.path.join(folder, name + "_history.csv"))
        H = H[H.step > H.step.max() - window]
        for col, key in (("P_kW", "P_kW"), ("T_max", "T_max"), ("uz_max", "U_max")):
            if mode == "mean":
                row[key] = float(H[col].mean())
            else:
                row[key] = float(H[col].mean())
                row[key + "_min"], row[key + "_max"] = float(H[col].min()), float(H[col].max())
    row["axis_min"] = float(s["uz"][:, 0].min())
    row["z_stag_mm"] = stagnation_mm(s["z"], s["uz"][:, 0])
    rows.append(row)

df = pd.DataFrame(rows)
os.makedirs("data/mesh_study", exist_ok=True)
df.to_csv("data/mesh_study/mesh_table.csv", index=False)

# Table B1 as printed in the paper
def fmt(r, key, nd):
    if r["taken_from"] == "range":
        return f"{r[key + '_min']:.{nd}f}-{r[key + '_max']:.{nd}f}"
    return f"{r[key]:.{nd}f}"

print(f"{'Grid':<11}{'cells':>7}  {'Nz x Nr':<10}{'P (kW)':>12}{'T_max (K)':>13}{'U_max (m/s)':>15}{'min u_z':>9}{'stag (mm)':>11}")
for _, r in df.iterrows():
    print(f"{r.mesh:<11}{r.cells:>7}  {f'{r.Nz} x {r.Nr}':<10}{fmt(r, 'P_kW', 2):>12}{fmt(r, 'T_max', 0):>13}"
          f"{fmt(r, 'U_max', 2):>15}{r.axis_min:>9.2f}{r.z_stag_mm:>11.1f}")

# Figure B2: centreline profiles on the four grids
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5))
style = {"Coarse": ("0.6", ":"), "Production": ("k", "-"), "Fine": ("#0072B2", "--"), "Finest": ("#D55E00", "-.")}
for label, s in states:
    c, ls = style[label]
    axs[0].plot(s["z"] * 1e3, s["T"][:, 0], color=c, ls=ls, lw=1.3, label=f"{label} ({s['T'].size} cells)")
    axs[1].plot(s["z"] * 1e3, s["uz"][:, 0], color=c, ls=ls, lw=1.3)
axs[0].set_ylabel("Centreline $T$ (K)")
axs[1].set_ylabel("Centreline $u_z$ (m s$^{-1}$)")
for a, t in zip(axs, "ab"):
    a.set_xlabel("$z$ (mm)"); a.set_xlim(0, 200); a.set_title(f"({t})", loc="left", fontsize=8)
    a.grid(True, color="0.93", lw=0.5)
axs[1].axhline(0, color="0.6", lw=0.6)
axs[0].legend(frameon=False, fontsize=7.6, loc="lower right")
fig.tight_layout()
os.makedirs(OUT_FIG, exist_ok=True)
for ext in ("pdf", "svg"):
    fig.savefig(f"{OUT_FIG}/fig_mesh_profiles.{ext}")
fig.savefig(f"{OUT_FIG}/fig_mesh_profiles.png", dpi=600)
print(f"-> data/mesh_study/mesh_table.csv, {OUT_FIG}/fig_mesh_profiles.pdf|svg|png")
