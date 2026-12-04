"""Figures for the revised JPhysD manuscript (vector PDF + SVG + 600 dpi PNG) -> outputs/figures"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _sys.path.insert(2, str(_ROOT / "scripts" / "particles")); _os.chdir(_ROOT)
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs/figures"
import Post_Process.plot_rev2 as PR
PR.FIELD_INFO["uz"]["label"] = "$u_z$ (m s$^{-1}$)"
PR.FIELD_INFO["T"]["label"] = "$T$ (K)"
PR.FIELD_INFO["U"]["label"] = "$|\\mathbf{u}|$ (m s$^{-1}$)"
PR.FIELD_INFO["joule"]["label"] = "$Q_J$ (MW m$^{-3}$)"
def lab(s):
    m = s.get("meta", {}); t = f"{s['P_kW']:.1f} kW, {m.get('carrier_slpm', 1.0):g} slpm"
    return t
PR.label = lab
def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "svg"): fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600); plt.close(fig)

def fig_reference():
    s = PR.load_state("P05_Q1")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.9), sharex=True)
    PR.plot_torch(s, left="T", right="uz", ax=axes[0], title="(a)")
    PR.plot_torch(s, left="joule", right="U", ax=axes[1], title="(b)")
    axes[0].set_xlabel("")
    fig.subplots_adjust(hspace=0.25)
    save(fig, "fig_5kW_reference")

def fig_trends():
    s = pd.read_csv("data/plasma_states/summary_rev2.csv")
    p = s[(s.carrier_slpm == 1) & (s.rad_factor == 1)].sort_values("I_A")
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.6)); ax = ax.ravel()
    a = ax[0]; a.plot(p.I_A, p.P_abs_kW, "o-", color="k", ms=3, lw=1.2)
    a.set_xlabel("Coil current $I_c$ (A)"); a.set_ylabel("Absorbed power $P$ (kW)")
    a = ax[1]; a.plot(p.P_abs_kW, p.T_max_K, "o-", color="k", ms=3, lw=1.2)
    a.set_xlabel("$P$ (kW)"); a.set_ylabel("$T_{max}$ (K)")
    a = ax[2]
    a.plot(p.P_abs_kW, p.uz_max_m_s, "o-", color="k", ms=3, lw=1.2, label="$U_{max}$")
    a.plot(p.P_abs_kW, -p.uz_eddy_min_m_s, "s--", color="#0072B2", ms=3, lw=1.1, label="eddy reverse")
    a.plot(p.P_abs_kW, -p.uz_axis_min_m_s, "^:", color="#D55E00", ms=3, lw=1.1, label="axis reverse")
    a.set_xlabel("$P$ (kW)"); a.set_ylabel("Velocity (m s$^{-1}$)"); a.legend(frameon=False, fontsize=7.6, loc="center right", bbox_to_anchor=(1.0, 0.55), ncol=1)
    a = ax[3]
    a.plot(p.P_abs_kW, p.P_rad_pct, "o-", color="k", ms=3, lw=1.2, label="radiation")
    a.plot(p.P_abs_kW, 100 * p.P_wall_outer_kW / p.P_abs_kW, "s--", color="#0072B2", ms=3, lw=1.1, label="confinement tube")
    a.set_xlabel("$P$ (kW)"); a.set_ylabel("Share of $P$ (%)"); a.legend(frameon=False, fontsize=7.6, loc="lower right")
    for x, t in zip(ax, "abcd"):
        x.set_title(f"({t})", loc="left", fontsize=8)
        x.grid(True, color="0.93", lw=0.5)
    ax[1].set_ylim(9600, 10600)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, "fig_power_trends")

def fig_series():
    PR._save = lambda fig, save: (fig.savefig(save + ".pdf"), fig.savefig(save + ".svg"), fig.savefig(save + ".png", dpi=600))
    fig = PR.plot_series(["P02_Q1", "P05_Q1", "P10_Q1", "P15_Q1"], field="T", partner="U", save=os.path.join(OUT, "fig_power_series_T_U"))
    plt.close("all")
    PR.plot_axis_profiles(["P02_Q1", "P05_Q1", "P10_Q1", "P15_Q1"], save=os.path.join(OUT, "fig_power_series_profiles"))
    plt.close("all")
    PR.plot_series(["P05_Q1", "P05_Q2", "P05_Q3"], field="uz", partner="T", save=os.path.join(OUT, "fig_carrier_5kW_uz_T"))
    plt.close("all")


def fig_particles():
    import analyse_particles as A
    A.FIG = OUT
    A.save = save
    new_all = pd.concat([pd.read_csv("data/particle_results/power.csv"), pd.read_csv("data/particle_results/power_ext.csv")], ignore_index=True)
    new_all = A.flags(new_all)
    new = new_all[new_all["dp0_um"] <= 400]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    A.fig_fate_fractions(new, "", None, ax=ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.2)
    save(fig, "fig_fates_vs_power")
    fig_envelope_panels(A, new_all)
    A.fig_failure_maps(new_all, "fig_failure_modes")
    car = {q: pd.read_csv(f"data/particle_results/carrier_Q{q}.csv") for q in (1, 2, 3)}
    A.fig_carrier(car, "fig_carrier_recovery")

def fig_envelope_panels(A, df):
    """Figure 10: (a) baseline envelopes over the recovered share; (b) mass-loss limit L and
    (c) position fraction F varied one at a time; (d) number of cells inside each envelope."""
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 5.4))
    a = ax[0, 0]
    base = A.flags(df, 10.0)
    d, P, fs = A.grid(base, "success")
    _, _, ft = A.grid(base, "thermal")
    pc = a.pcolormesh(P, d, fs * 100, cmap="Blues", vmin=0, vmax=100, shading="nearest")
    a.contour(P, d, ft, levels=[0.5], colors="k", linewidths=1.3, linestyles="--")
    a.contour(P, d, fs, levels=[0.5], colors="k", linewidths=1.3, linestyles="-")
    cb = fig.colorbar(pc, cax=a.inset_axes([1.03, 0.0, 0.045, 1.0]))
    cb.set_label("Recovered share (%)", fontsize=7.6)
    a.set_title("(a) Baseline, $L$ = 10%, $F$ = 50%", loc="left", fontsize=8)
    cols = ("#0072B2", "k", "#D55E00")
    for a, var, vals, lab, ttl in ((ax[0, 1], "L", (5.0, 10.0, 20.0), "$L$ = {:g}%", "(b) Mass-loss limit, $F$ = 50%"),
                                   (ax[1, 0], "F", (0.3, 0.5, 0.7), "$F$ = {:g}%", "(c) Position fraction, $L$ = 10%")):
        hs = []
        for v, c in zip(vals, cols):
            L, F = (v, 0.5) if var == "L" else (10.0, v)
            f = A.flags(df, L)
            _, _, ftv = A.grid(f, "thermal")
            _, _, fsv = A.grid(f, "success")
            lw = 1.4 if c == "k" else 1.1
            a.contour(P, d, ftv, levels=[F], colors=[c], linewidths=lw, linestyles="--")
            a.contour(P, d, fsv, levels=[F], colors=[c], linewidths=lw, linestyles="-")
            hs.append(Line2D([], [], color=c, lw=lw, label=lab.format(v if var == "L" else 100 * v)))
        a.legend(handles=hs, frameon=False, loc="upper right", fontsize=7.6, bbox_to_anchor=(1.0, 0.97))
        a.set_title(ttl, loc="left", fontsize=8)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlim(P.min() - 0.5, P.max() + 0.5); a.set_ylim(d.min() - 5, d.max() + 5)
        a.set_xlabel("Absorbed power (kW)"); a.set_ylabel("Initial diameter (µm)")
    t = A.envelope_table(df)
    rows = [(5.0, 0.5), (10.0, 0.5), (20.0, 0.5), (10.0, 0.3), (10.0, 0.7)]
    labs = ["5%", "10%", "20%", "30%", "70%"]
    th = [int(t[(t.mass_loss_limit_pct == L) & (t.position_fraction == F)].thermal_cells.iloc[0]) for L, F in rows]
    rc = [int(t[(t.mass_loss_limit_pct == L) & (t.position_fraction == F)].recovery_cells.iloc[0]) for L, F in rows]
    a = ax[1, 1]; x = np.arange(len(rows)) * 1.4; w = 0.6
    a.bar(x - w / 2, th, w, color="white", edgecolor="k", hatch="////", lw=0.8, label="Thermal")
    a.bar(x + w / 2, rc, w, color="#2b6cb0", edgecolor="k", lw=0.8, label="Recovery")
    for xi, v in zip(x, rc): a.text(xi + w / 2, v + 8, str(v), ha="center", va="bottom", fontsize=7)
    for xi, v in zip(x, th): a.text(xi - w / 2, v + 8, str(v), ha="center", va="bottom", fontsize=7)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=7.6)
    a.text(1.4, -0.2, "$L$ ($F$ = 50%)", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.6)
    a.text(3.5 * 1.4, -0.2, "$F$ ($L$ = 10%)", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.6)
    a.axvline(2.5 * 1.4, color="0.7", lw=0.6)
    a.set_ylabel("Cells inside the envelope"); a.set_ylim(0, 640)
    a.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.6, bbox_to_anchor=(0.5, 1.02))
    a.set_title("(d) Envelope size (826 cells)", loc="left", fontsize=8)
    fig.legend(handles=[Line2D([], [], color="k", ls="--", lw=1.2, label="Thermal envelope"),
                        Line2D([], [], color="k", ls="-", lw=1.2, label="Recovery envelope")],
               frameon=False, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=4.0, h_pad=1.6)
    save(fig, "fig_envelopes")


def fig_trajectories():
    import analyse_particles as A
    A.FIG = OUT
    A.save = save
    A.fig_trajectories([("data/plasma_states/P05_Q1.npz", 1, "5 kW, 1 slpm"),
                        ("data/plasma_states/P05_Q3.npz", 3, "5 kW, 3 slpm"),
                        ("data/plasma_states/P15_Q1.npz", 1, "15 kW, 1 slpm")], name="fig_trajectories")


if __name__ == "__main__":
    which = sys.argv[1:] or ["reference", "trends", "series", "particles", "trajectories"]
    for w in which: globals()["fig_" + w]()
