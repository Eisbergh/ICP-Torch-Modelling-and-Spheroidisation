"""
Electromagnetic benchmarks of Appendix A (figures A1-A3, table A1).

1. Coupled 5 kW solution against Bernardi et al. (2003a)
   The tangential electric field E_theta and the axial magnetic field intensity H_z of the present
   5 kW reference solution (data/plasma_states/P05_Q1.npz) are compared with the standard-approach
   (ST) curves of Bernardi et al., Eur. Phys. J. D 27, 55-72 (2003), figures 7-14 panel (a),
   along the radial line z = 102 mm and the axial line r = 25 mm (the torch wall).
   The curves were extracted from the vector graphics of the published PDF by
   scripts/validation/extract_bernardi_em_profiles.py (data/validation/bernardi2003a_em/).
   Both calculations are coupled solutions of the same torch at 5 kW, so the comparison
   tests the whole model, not the field solver in isolation.

   E_theta is taken from the stored vector potential (E = -i omega A).
   H_z is recomputed from A with ElectroMagnetic.BzBr_nonuniform (derivatives exact for
   quadratics on the stretched grid). The production stencil ElectroMagnetic.BzBr is also
   evaluated and reported; it differs only within ~2 mm of the axis (docs/known_limitations.md).

   Deviation metric (table A1): mean absolute difference over the common range of the two curves,
   divided by the range (max - min) of the published curve, in per cent; the maximum is given too.
   For the radial lines the script also finds the radial offset of the present profile that minimises
   the deviation (quoted in the text of appendix A).

2. Skin-depth test (Busse et al. 2021, figure 4)
   Uniform conductivity 2500 S/m everywhere in the domain, 3 MHz. |H| on the radial line through the
   middle coil turn (z = 92 mm), normalised by its wall value, against exp(-x/delta) with x the distance
   from the wall. Solved with ElectroMagnetic.magnetic_vector_solver_direct: the fixed-point iteration
   of the production solver diverges for this case because the conductor reaches the boundary.

Outputs
    outputs/figures/figA_E_bernardi.{pdf,svg,png}      figure A1
    outputs/figures/figA_H_bernardi.{pdf,svg,png}      figure A2
    outputs/figures/figA_skin_depth.{pdf,svg,png}      figure A3
    outputs/validation/em_bernardi_deviation.csv       table A1
    outputs/validation/em_skin_depth.csv               skin-depth profile and differences

Usage:  python scripts/validation/em_benchmarks.py
"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _os.chdir(_ROOT)
_os.environ.setdefault("ICP_MESH", "Produc")

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import input as inp
from Fundamental_Methods.magnetic_field import ElectroMagnetic

BERN = "data/validation/bernardi2003a_em"
FIG = "outputs/figures"
TAB = "outputs/validation"
Z_RADIAL = 0.102      # m, radial comparison line
R_AXIAL = 0.025       # m, axial comparison line (torch wall)
SIGMA_SKIN = 2500.0   # S/m

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})
C_REF, C_OURS, C_PROD = "#D55E00", "k", "0.55"


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{FIG}/{name}.{ext}")
    fig.savefig(f"{FIG}/{name}.png", dpi=600)
    plt.close(fig)


def bernardi(fig, name):
    d = pd.read_csv(f"{BERN}/bernardi2003a_fig{fig}a_{name}.csv")
    x = d.iloc[:, 0].to_numpy()
    o = np.argsort(x, kind="stable")
    return x[o], d["value_SI"].to_numpy()[o]


def radial_line(F, Z, z0):
    """Linear interpolation in z of a cell-centred field onto the line z = z0."""
    z = Z[:, 0]
    i = np.searchsorted(z, z0) - 1
    w = (z0 - z[i]) / (z[i + 1] - z[i])
    return (1 - w) * F[i, :] + w * F[i + 1, :]


def axial_line(F, R, r0):
    """Line r = r0: linear interpolation (or extrapolation beyond the last cell centre) in r."""
    r = R[0, :]
    w = (r0 - r[-2]) / (r[-1] - r[-2])
    return (1 - w) * F[:, -2] + w * F[:, -1]


def deviation(x, y, xr, yr):
    lo, hi = max(x.min(), xr.min()), min(x.max(), xr.max())
    xx = np.linspace(lo, hi, 2000)
    ref = np.interp(xx, xr, yr)
    diff = np.abs(np.interp(xx, x, y) - ref)
    span = ref.max() - ref.min()
    return 100 * diff.mean() / span, 100 * diff.max() / span, lo, hi


# --------------------------------------------------------------------------------------------- #
# 1. Bernardi et al. (2003a)                                                                    #
# --------------------------------------------------------------------------------------------- #
CASES = [  # (figure no., file key, quantity, part, line)
    (7, "E_real_radial", "E", "real", "radial"), (8, "E_imag_radial", "E", "imag", "radial"),
    (11, "E_real_axial", "E", "real", "axial"), (12, "E_imag_axial", "E", "imag", "axial"),
    (9, "Hz_real_radial", "Hz", "real", "radial"), (10, "Hz_imag_radial", "Hz", "imag", "radial"),
    (13, "Hz_real_axial", "Hz", "real", "axial"), (14, "Hz_imag_axial", "Hz", "imag", "axial"),
]


def bernardi_comparison():
    d = np.load("data/plasma_states/P05_Q1.npz")
    mag = inp.magclass
    R, Z = mag.R, mag.Z
    A = d["A"]
    fields = {"E": -1j * mag.omega * A,
              "Hz": mag.BzBr_nonuniform(A)[2],
              "Hz_prod": mag.BzBr(A)[2]}
    rows, curves = [], {}
    for fig, key, q, part, line in CASES:
        xr, yr = bernardi(fig, key)
        out = {}
        for tag in ([q, "Hz_prod"] if q == "Hz" else [q]):
            F = getattr(fields[tag], part)
            if line == "radial":
                x, y = R[0, :], radial_line(F, Z, Z_RADIAL)
            else:
                x, y = Z[:, 0], axial_line(F, R, R_AXIAL)
            out[tag] = (x, y)
        curves[key] = (xr, yr, out)
        mean, mx, lo, hi = deviation(*out[q], xr, yr)
        row = dict(quantity=q, part=part, line=("z = 102 mm" if line == "radial" else "r = 25 mm"),
                   bernardi_figure=f"{fig}(a)", range_mm=f"{lo*1e3:.0f}-{hi*1e3:.0f}",
                   mean_dev_pct=mean, max_dev_pct=mx)
        if line == "radial":
            # radial offset that minimises the mean deviation (search +-2 mm in 0.1 mm steps)
            best = min((deviation(out[q][0] + sh, out[q][1], xr, yr)[0], sh) for sh in np.arange(-2e-3, 2.05e-3, 1e-4))
            row["best_radial_shift_mm"], row["mean_dev_pct_after_shift"] = best[1] * 1e3, best[0]
        if q == "Hz":
            row["mean_dev_pct_production_stencil"] = deviation(*out["Hz_prod"], xr, yr)[0]
        rows.append(row)
    tab = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    tab.to_csv(f"{TAB}/em_bernardi_deviation.csv", index=False)

    units = {"E": ("$E_\\theta$", "V m$^{-1}$", 1.0), "Hz": ("$H_z$", "kA m$^{-1}$", 1e-3)}
    for q, name in (("E", "figA_E_bernardi"), ("Hz", "figA_H_bernardi")):
        fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
        keys = [c for c in CASES if c[2] == q]
        for a, (fno, key, _, part, line), t in zip(axs.ravel(), keys, "abcd"):
            xr, yr, out = curves[key]
            sym, unit, sc = units[q]
            lab_part = "Re" if part == "real" else "Im"
            if line == "radial":
                m = xr <= 0.0255
                a.plot(xr[m] * 1e3, yr[m] * sc, color=C_REF, ls="-.", lw=1.3, label="Bernardi et al. (ST)")
                a.set_xlabel("$r$ (mm)"); a.set_xlim(0, 25)
                ttl = f"({t}) $z$ = 102 mm"
            else:
                a.plot(xr * 1e3, yr * sc, color=C_REF, ls="-.", lw=1.3, label="Bernardi et al. (ST)")
                a.set_xlabel("$z$ (mm)"); a.set_xlim(0, 200)
                ttl = f"({t}) $r$ = 25 mm"
            if q == "Hz":
                x, y = out["Hz_prod"]
                a.plot(x * 1e3, y * sc, color=C_PROD, ls=":", lw=1.1, label="Present, production stencil")
            x, y = out[q]
            a.plot(x * 1e3, y * sc, color=C_OURS, lw=1.5, label="Present model")
            a.set_ylabel(f"{lab_part} {sym} ({unit})")
            a.set_title(ttl, loc="left", fontsize=8)
            a.grid(True, color="0.93", lw=0.5)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        save(fig, name)
    return tab


# --------------------------------------------------------------------------------------------- #
# 2. Skin depth                                                                                 #
# --------------------------------------------------------------------------------------------- #
def skin_depth():
    mag = ElectroMagnetic(grid=inp.grid, Coils=inp.Coils, omega=inp.OMEGA, mu0=inp.MU0, Ic=inp.IC,
                          sigmaf=lambda T: np.full_like(T, SIGMA_SKIN, dtype=float))
    A, bc_residual = mag.magnetic_vector_solver_direct(temp=np.full_like(mag.R, 300.0))
    delta = np.sqrt(2.0 / (inp.OMEGA * inp.MU0 * SIGMA_SKIN))
    z_mid = inp.Coils[len(inp.Coils) // 2, 0]
    out = {}
    for tag, fn in (("nonuniform", mag.BzBr_nonuniform), ("production", mag.BzBr)):
        _, _, Hz, Hr = fn(A)
        H = np.sqrt(np.abs(radial_line(Hz, mag.Z, z_mid)) ** 2 + np.abs(radial_line(Hr, mag.Z, z_mid)) ** 2)
        x = inp.torch.Lr - mag.R[0, :]
        o = np.argsort(x)
        x, H = x[o], H[o]
        H0 = H[0] - (H[1] - H[0]) / (x[1] - x[0]) * x[0]     # wall value, linear extrapolation
        out[tag] = (x, H / H0)
    x, h = out["nonuniform"]
    ana = np.exp(-x / delta)
    rd = 100 * np.abs(h - ana) / ana
    in_delta = x <= delta
    summary = dict(delta_mm=delta * 1e3, boundary_residual=bc_residual,
                   H_at_delta=float(np.interp(delta, x, h)),
                   diff_at_delta_pct=float(100 * abs(np.interp(delta, x, h) - np.exp(-1)) / np.exp(-1)),
                   max_diff_inside_delta_pct=float(rd[in_delta].max()),
                   mean_diff_inside_delta_pct=float(rd[in_delta].mean()))
    xp, hp = out["production"]
    summary["diff_at_delta_pct_production_stencil"] = float(
        100 * abs(np.interp(delta, xp, hp) - np.exp(-1)) / np.exp(-1))
    os.makedirs(TAB, exist_ok=True)
    pd.DataFrame(dict(x_mm=x * 1e3, H_over_H0=h, analytic=ana, rel_diff_pct=rd,
                      H_over_H0_production_stencil=np.interp(x, xp, hp))).to_csv(f"{TAB}/em_skin_depth.csv", index=False)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    xx = np.linspace(0, inp.torch.Lr, 300)
    axs[0].plot(xx * 1e3, np.exp(-xx / delta), color=C_REF, ls="-.", lw=1.3, label="Analytic, exp($-d_w/\\delta$)")
    axs[0].plot(x * 1e3, h, color=C_OURS, lw=1.5, label="Present solver")
    axs[0].set_ylabel("$|H|/|H_0|$"); axs[0].set_xlim(0, 25); axs[0].set_ylim(0, 1.05)
    axs[0].legend(frameon=False, fontsize=8.2)
    m = x <= 2 * delta
    axs[1].plot(x[m] * 1e3, rd[m], color=C_OURS, lw=1.5, marker="o", ms=2.5)
    axs[1].set_ylabel("Relative difference (%)"); axs[1].set_xlim(0, 2 * delta * 1e3); axs[1].set_ylim(bottom=0)
    for a, t in zip(axs, "ab"):
        a.axvline(delta * 1e3, color="0.55", ls=":", lw=0.8)
        a.set_xlabel("Distance from the wall, $d_w$ (mm)")
        a.set_title(f"({t})", loc="left", fontsize=8)
        a.grid(True, color="0.93", lw=0.5)
    fig.tight_layout()
    save(fig, "figA_skin_depth")
    return summary


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    tab = bernardi_comparison()
    print(tab.round(2).to_string(index=False))
    s = skin_depth()
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    print(f"-> {FIG}/figA_*.pdf|svg|png, {TAB}/em_*.csv")
