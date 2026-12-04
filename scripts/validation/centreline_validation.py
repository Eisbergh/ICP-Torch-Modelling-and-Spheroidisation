"""
Centreline validation at 5 kW against published PL-50 solutions (section 4.1, figure 3, table 3,
and figure R1 of the response letter).

Inputs
    data/plasma_states/P05_Q1.npz                                 present model, corrected code
    data/submitted_version/plasma_states/161_steady_produc.npz    present model, submitted code (letter figure)
    data/validation/centreline_5kW/*.csv                          published curves, digitised (see data/validation/README.md)

Outputs
    outputs/figures/validation_centreline_paper.{pdf,svg,png}     figure 3 of the paper
    outputs/figures/validation_centreline_letter.{pdf,svg,png}    figure R1 of the response letter
    outputs/validation/centreline_features.csv                    table 3 (features of the centreline velocity)
    outputs/validation/centreline_temperature_rms.csv             RMS temperature differences quoted in section 4.1

Usage:  python scripts/validation/centreline_validation.py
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

VAL = "data/validation/centreline_5kW"
FIG = "outputs/figures"
TAB = "outputs/validation"
PROBE_TIP_MM = 50.0
COILS_MM = (63.0, 92.0, 121.0)       # coil-turn centres; the shaded bands are +-3 mm
RMS_WINDOW_U = (55.0, 200.0)         # mm, velocity RMS window (table 3)
RMS_START_T = 65.0                   # mm, temperature RMS beyond the ignition front

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})

# Okabe-Ito colours; line style also distinguishes every curve
PUBLISHED_U = [  # label, file, value column, colour, style
    ("Xue et al., EF model", "xue_fig14b_EF.csv", "uz_m_s", "#CC79A7", ":"),
    ("Xue et al., ST model", "xue_fig14b_ST.csv", "uz_m_s", "#009E73", "--"),
    ("Busse et al.", "busse_fig8b_uz.csv", "value", "#0072B2", "-"),
    ("Bernardi et al.", "bernardi_fig19b_uz.csv", "value", "#D55E00", "-."),
]
PUBLISHED_T = [
    ("Busse et al.", "busse_fig8a_T.csv", "value", "#0072B2", "-"),
    ("Bernardi et al.", "bernardi_fig19a_T.csv", "value", "#D55E00", "-."),
]


def read_curve(fname, col):
    d = pd.read_csv(os.path.join(VAL, fname))
    z = d["z_m"].to_numpy() * 1e3
    v = d[col].to_numpy()
    order = np.argsort(z, kind="stable")
    return z[order], v[order]


def axis_profile(path):
    s = load_state(path)
    return s["z"] * 1e3, s["uz"][:, 0], s["T"][:, 0]


def first_sample(z, u, start, sign):
    """First sample at z >= start with u < 0 (sign=-1) or u >= 0 (sign=+1). Digitised curves are dense
    (0.2-0.5 mm), so no interpolation between samples is applied."""
    m = z >= start
    hit = (u[m] < 0) if sign < 0 else (u[m] >= 0)
    return float(z[m][hit][0]) if hit.any() else np.nan


def rms_difference(z, v, zr, vr, z0, z1, n=1000):
    """RMS of v - vr on n uniformly spaced points in [z0, min(z1, end of both curves)]."""
    zz = np.linspace(z0, min(z1, z.max(), zr.max()), n)
    return float(np.sqrt(np.mean((np.interp(zz, z, v) - np.interp(zz, zr, vr)) ** 2)))


def features(z, u, ref=None):
    """Stagnation point, reverse-flow minimum, return to forward flow, downstream maximum, outlet value, RMS."""
    stag = first_sample(z, u, PROBE_TIP_MM, -1)
    ret = first_sample(z, u, stag, +1)
    m = (z >= PROBE_TIP_MM) & (z <= ret)
    i_min = np.argmin(np.where(m, u, np.inf))
    m2 = z >= ret
    i_max = np.argmax(np.where(m2, u, -np.inf))
    row = dict(stagnation_mm=stag, u_min=u[i_min], z_min_mm=z[i_min], return_mm=ret,
               u_max=u[i_max], z_max_mm=z[i_max], u_outlet=u[-1])
    if ref is not None:
        row["rms_vs_present"] = rms_difference(z, u, *ref, *RMS_WINDOW_U)
    return row


def plot(present, submitted, name):
    zP, uP, TP = present
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for a in axs:
        for c in COILS_MM:
            a.axvspan(c - 3, c + 3, color="#EADBCF", alpha=0.6, lw=0, zorder=0)
        a.axvline(PROBE_TIP_MM, color="0.2", lw=1.0, ls=":", zorder=1)
        a.set_xlim(0, 200); a.set_xticks(range(0, 201, 50)); a.set_xlabel("$z$ (mm)"); a.grid(True, color="0.93", lw=0.5)
    handles = []
    for lab, f, col, c, ls in PUBLISHED_U:
        z, v = read_curve(f, col)
        h, = axs[1].plot(z, v, color=c, ls=ls, lw=1.2, label=lab)
        handles.append(h)
        for labT, fT, colT, _, _ in PUBLISHED_T:
            if labT == lab:
                zt, vt = read_curve(fT, colT)
                axs[0].plot(zt, vt, color=c, ls=ls, lw=1.2)
    if submitted is not None:
        zS, uS, TS = submitted
        axs[0].plot(zS, TS, color="0.55", ls="--", lw=1.3)
        h, = axs[1].plot(zS, uS, color="0.55", ls="--", lw=1.3, label="Present model, submitted code")
        handles.append(h)
    lbl = "Present model, corrected code" if submitted is not None else "Present model"
    axs[0].plot(zP, TP, color="k", lw=1.8)
    h, = axs[1].plot(zP, uP, color="k", lw=1.8, label=lbl)
    handles.append(h)
    axs[1].axhline(0, color="0.6", lw=0.6)
    axs[0].set_ylabel("Centreline $T$ (K)"); axs[0].set_ylim(0, 10500)
    axs[1].set_ylabel("Centreline $u_z$ (m s$^{-1}$)"); axs[1].set_ylim(-10, 20)
    for a, t in zip(axs, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.2,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{FIG}/{name}.{ext}")
    fig.savefig(f"{FIG}/{name}.png", dpi=600)
    plt.close(fig)


def main():
    present = axis_profile("data/plasma_states/P05_Q1.npz")
    submitted = axis_profile("data/submitted_version/plasma_states/161_steady_produc.npz")
    plot(present, None, "validation_centreline_paper")
    plot(present, submitted, "validation_centreline_letter")

    zP, uP, TP = present
    rows = [dict(solution="Present", **features(zP, uP))]
    for lab, f, col, _, _ in [PUBLISHED_U[2], PUBLISHED_U[3], PUBLISHED_U[1], PUBLISHED_U[0]]:
        z, v = read_curve(f, col)
        rows.append(dict(solution=lab, **features(z, v, ref=(zP, uP))))
    zS, uS, _ = submitted
    rows.append(dict(solution="Present model, submitted code", **features(zS, uS, ref=(zP, uP))))
    tab = pd.DataFrame(rows)
    # RMS difference of the corrected and the submitted model from Busse et al. (response letter, R3.5)
    zB, uB = read_curve(PUBLISHED_U[2][1], PUBLISHED_U[2][2])
    tab["rms_vs_busse"] = np.nan
    tab.loc[0, "rms_vs_busse"] = rms_difference(zP, uP, zB, uB, *RMS_WINDOW_U)
    tab.loc[len(tab) - 1, "rms_vs_busse"] = rms_difference(zS, uS, zB, uB, *RMS_WINDOW_U)

    t_rows = []
    for lab, f, col, _, _ in PUBLISHED_T:
        z, v = read_curve(f, col)
        rms = rms_difference(z, v, zP, TP, RMS_START_T, 200.0)
        zz = np.linspace(RMS_START_T, min(200.0, z.max()), 1000)
        t_rows.append(dict(solution=lab, rms_K=rms, rms_pct=100 * rms / float(np.mean(np.interp(zz, zP, TP)))))
    os.makedirs(TAB, exist_ok=True)
    tab.to_csv(f"{TAB}/centreline_features.csv", index=False)
    pd.DataFrame(t_rows).to_csv(f"{TAB}/centreline_temperature_rms.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string(index=False))
    print(pd.DataFrame(t_rows).round(2).to_string(index=False))
    print(f"-> {FIG}/validation_centreline_paper|letter.pdf|svg|png, {TAB}/centreline_*.csv")


if __name__ == "__main__":
    main()
