"""
Power sweep of the submitted and the corrected code (response letter, figure R2).

Reads the 1 slpm states of both codes,
    data/submitted_version/plasma_states/<I>_steady.npz   submitted code (coil currents 120-260 A)
    data/plasma_states/P02_Q1 ... P15_Q1.npz              corrected code (2-15 kW)
and writes
    data/plasma_states/old_vs_new_power_sweep.csv
    outputs/figures/old_vs_new_trends.{pdf,svg,png}

Usage:  python scripts/plasma/compare_submitted_corrected.py
"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _os.chdir(_ROOT)

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import Post_Process.plot_rev2 as PR

Z_TIP = 0.0495  # m, probe and intermediate-tube tips (as in summarise_plasma.py)
OLD = [f"data/submitted_version/plasma_states/{n}.npz" for n in
       ("120_steady", "134_steady", "147_steady", "161_steady_produc", "173_steady", "183_steady", "194_steady",
        "204_steady", "214_steady", "223_steady", "232_steady", "240_steady", "250_steady", "260_steady")]
NEW = [f"data/plasma_states/P{p:02d}_Q1.npz" for p in range(2, 16)]


def recirculation(path):
    """Cell-centred axial velocity downstream of the probe tip (fluid cells only):
    strongest reverse flow off the axis (r > 2 mm), strongest reverse flow on the axis,
    and the first axial position where the on-axis velocity becomes negative."""
    st = PR.load_state(path)
    z, r, uz = st["z"], st["r"], st["uz"]
    Z, R = np.meshgrid(z, r, indexing="ij")
    m = (Z > Z_TIP) & (R > 2e-3) & ~st["solid"]
    eddy = float(np.where(m, uz, 0.0).min())
    ax, s = uz[:, 0], z > Z_TIP
    neg = s & (ax < 0)
    return eddy, float(ax[s].min()), float(z[neg][0] * 1e3) if neg.any() else np.nan


rows = []
for code, files in (("old", OLD), ("new", NEW)):
    for path in files:
        d = np.load(path)
        T = d["T"][1:-1, 1:-1]
        uz_c = 0.5 * (d["uz"][1:, 1:-1] + d["uz"][:-1, 1:-1])
        eddy, axis_min, z_stag = recirculation(path)
        rows.append(dict(code=code, case=os.path.basename(path)[:-4],
                         P_kW=float((d["P"] * d["volume"]).sum() / 1e3), T_max_K=float(T.max()),
                         U_max_m_s=float(uz_c.max()), uz_axis_min_m_s=axis_min, z_axis_stag_mm=z_stag,
                         uz_eddy_min_m_s=eddy, V_T_gt_8000K_cm3=float((d["volume"] * (T > 8000)).sum() * 1e6),
                         joule_max_W_m3=float(d["P"].max())))
df = pd.DataFrame(rows)
df = pd.concat([df[df.code == "old"].sort_values("P_kW"), df[df.code == "new"].sort_values("P_kW")])
df.to_csv("data/plasma_states/old_vs_new_power_sweep.csv", index=False)
print(df.round(3).to_string(index=False))
os.makedirs("outputs/figures", exist_ok=True)
PR.plot_old_vs_new_trends(save="outputs/figures/old_vs_new_trends")
import matplotlib.pyplot as plt
plt.gcf().savefig("outputs/figures/old_vs_new_trends.png", dpi=600)
print("-> data/plasma_states/old_vs_new_power_sweep.csv, outputs/figures/old_vs_new_trends.pdf|svg|png")
