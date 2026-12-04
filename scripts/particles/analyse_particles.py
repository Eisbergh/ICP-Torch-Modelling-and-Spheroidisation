"""
Analysis and figures for the revision particle studies
(data/particle_results/*.csv, written by scripts/particles/run_particles.py).

    python scripts/particles/analyse_particles.py          -> outputs/particle_analysis/*.pdf|svg|png
                                                 data/particle_results/summary_*.csv

Definitions (per trajectory):
  thermal  : fully melted and mass loss <= L          (any final fate)
  success  : thermal and recovered at the outlet       (outcome == "successful")
Per (power, diameter) cell the fraction is taken over the 8 radial injection
positions; a cell is inside an envelope when that fraction >= F.
Baseline L = 10 %, F = 50 %; sensitivity L = 5 / 20 %, F = 30 / 70 %.
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "data/particle_results"
FIG = "outputs/particle_analysis"   # particle-study figures, incl. response-letter figure R3
OLD = "data/submitted_version/particle_results.csv"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})

# Fate groups, in a fixed order with fixed colours (reference categorical palette).
GROUPS = [
    ("Recovered, molten, ≤10% loss", "#257de0"),
    ("Deposited on a wall", "#f47230"),
    ("Escaped upstream", "#6a4ce2"),
    ("Excess or total evaporation", "#ec4647"),
    ("Not fully melted", "#9a9a9a"),
]


def fate_group(row, L=10.0):
    o = row["outcome"]
    if o == "successful" and row["mass_loss_pct"] <= L:
        return GROUPS[0][0]
    if o == "wall_hit":
        return GROUPS[1][0]
    if o == "upstream_escape":
        return GROUPS[2][0]
    if o in ("excessive_evaporation", "fully_evaporated") or (
            o == "successful" and row["mass_loss_pct"] > L):
        return GROUPS[3][0]
    return GROUPS[4][0]


def flags(df, L=10.0):
    df = df.copy()
    df["thermal"] = df["fully_melted"].astype(bool) & (df["mass_loss_pct"] <= L) & \
        (df["outcome"] != "fully_evaporated")
    df["success"] = df["thermal"] & (df["outcome"].isin(["successful", "excessive_evaporation"])) \
        & (df["mass_loss_pct"] <= L)
    df["group"] = df.apply(fate_group, axis=1, L=L)
    df["P"] = df["power_kW"].round(0)
    return df


def grid(df, col):
    g = df.groupby(["P", "dp0_um"])[col].mean().unstack("P")
    return g.index.values, g.columns.values, g.values      # d, P, frac[d, P]


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".svg"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def fig_fate_fractions(df, title, name, ax=None):
    """Stacked share of trajectories by final fate versus power."""
    tab = pd.crosstab(df["P"], df["group"], normalize="index")
    tab = tab.reindex(columns=[g for g, _ in GROUPS], fill_value=0.0) * 100
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
    bottom = np.zeros(len(tab))
    for g, c in GROUPS:
        ax.bar(tab.index, tab[g], bottom=bottom, color=c, width=0.8,
               edgecolor="white", linewidth=1.0, label=g)
        bottom += tab[g].values
    ax.set_xlabel("Absorbed power (kW)")
    ax.set_ylabel("Share of trajectories (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title, loc="left")
    if own:
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        save(ax.figure, name)
    return tab


def fig_envelope(df, name, title, L_list=(10.0,), F_list=(0.5,), ax=None, legend=True):
    """Success fraction map with thermal (dashed) and recovery (solid) envelopes."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
    base = flags(df, 10.0)
    d, P, fs = grid(base, "success")
    pc = ax.pcolormesh(P, d, fs * 100, cmap="Blues", vmin=0, vmax=100, shading="nearest")
    styles = {(10.0, 0.5): ("k", 1.4)}
    for L in L_list:
        f = flags(df, L)
        _, _, ft = grid(f, "thermal")
        _, _, fsL = grid(f, "success")
        for F in F_list:
            col, lw = styles.get((L, F), ("0.35", 0.8))
            ax.contour(P, d, ft, levels=[F], colors=[col], linewidths=lw, linestyles="--")
            ax.contour(P, d, fsL, levels=[F], colors=[col], linewidths=lw, linestyles="-")
    ax.set_xlabel("Absorbed power (kW)")
    ax.set_ylabel("Initial diameter (µm)")
    ax.set_title(title, loc="left")
    if legend:
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color="k", ls="--", label="Thermal envelope (melted, ≤10% loss)"),
                           Line2D([], [], color="k", ls="-", label="Recovery envelope (+ reaches outlet)")],
                  frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    if own:
        cb = ax.figure.colorbar(pc, ax=ax, fraction=0.05, pad=0.02)
        cb.set_label("Recovered and molten, ≤10% loss (%)", fontsize=7)
        save(ax.figure, name)
    return pc


def fig_failure_maps(df, name):
    """Small multiples: share of radial positions in each failure mode."""
    f = flags(df)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
    for ax, (g, c) in zip(axes, GROUPS[1:]):
        f["_g"] = (f["group"] == g).astype(float)
        d, P, v = grid(f, "_g")
        pc = ax.pcolormesh(P, d, v * 100, cmap="Greys", vmin=0, vmax=100, shading="nearest")
        ax.set_title(g, loc="left", fontsize=7.5)
        ax.set_xlabel("Power (kW)")
    axes[0].set_ylabel("Initial diameter (µm)")
    cb = fig.colorbar(pc, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("Share of injection positions (%)", fontsize=7)
    save(fig, name)


def wall_location_table(df):
    w = df[df["outcome"] == "wall_hit"]
    return pd.crosstab(w["P"], w["wall_name"])


def fig_carrier(dfs, name):
    """Recovered fraction vs diameter for 1/2/3 slpm, panels for 5 and 10 kW."""
    colors = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
    for ax, P, t in zip(axes, (5, 10), "ab"):
        for q, df in dfs.items():
            f = flags(df)
            f = f[f["P"] == P]
            s = f.groupby("dp0_um")["success"].mean() * 100
            ax.plot(s.index, s.values, color=colors[q], lw=1.6, marker="o", ms=2.5,
                    label=f"{q} slpm")
        ax.set_title(f"({t}) {P} kW", loc="left")
        ax.set_xlabel("Initial diameter (µm)")
        ax.grid(True, color="0.92", lw=0.5)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Recovered and molten, ≤10% loss (%)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, name)


def envelope_table(df, L_list=(5.0, 10.0, 20.0), F_list=(0.3, 0.5, 0.7)):
    """Number of (power, diameter) cells inside each envelope, plus the diameter
    range per power at baseline."""
    rows = []
    for L in L_list:
        f = flags(df, L)
        for F in F_list:
            d, P, ft = grid(f, "thermal")
            _, _, fs = grid(f, "success")
            rows.append(dict(mass_loss_limit_pct=L, position_fraction=F,
                             thermal_cells=int((ft >= F).sum()),
                             recovery_cells=int((fs >= F).sum()),
                             total_cells=ft.size))
    return pd.DataFrame(rows)


def diameter_window(df, L=10.0, F=0.5):
    f = flags(df, L)
    d, P, ft = grid(f, "thermal")
    _, _, fs = grid(f, "success")
    out = []
    for j, p in enumerate(P):
        th = d[ft[:, j] >= F]
        sc = d[fs[:, j] >= F]
        out.append(dict(P_kW=p,
                        thermal_d_um=f"{th.min():.0f}–{th.max():.0f}" if th.size else "none",
                        thermal_n=th.size,
                        recovery_d_um=f"{sc.min():.0f}–{sc.max():.0f}" if sc.size else "none",
                        recovery_n=sc.size))
    return pd.DataFrame(out)


def main():
    os.makedirs(FIG, exist_ok=True)
    new_all = pd.read_csv(os.path.join(D, "power.csv"))
    ext = os.path.join(D, "power_ext.csv")          # 410-600 um extension
    if os.path.exists(ext):
        new_all = pd.concat([new_all, pd.read_csv(ext)], ignore_index=True)
    new_all = flags(new_all)
    new = new_all[new_all["dp0_um"] <= 400]          # same range as the submitted study
    old = flags(pd.read_csv(OLD)) if os.path.exists(OLD) else None

    # 1. fates vs power, new and old
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    t_new = fig_fate_fractions(new, "Corrected model", None, ax=axes[0])
    if old is not None:
        t_old = fig_fate_fractions(old, "Submitted model (walls reflect)", None, ax=axes[1])
        t_old.to_csv(os.path.join(D, "summary_fates_old.csv"))
    axes[1].set_ylabel("")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.05, -0.22), ncol=3)
    save(fig, "fates_vs_power_old_new")
    t_new.to_csv(os.path.join(D, "summary_fates_new.csv"))

    # 2. envelopes, baseline and sensitivity
    fig_envelope(new_all, "envelope_baseline", "Corrected model, 1 slpm")
    fig_envelope(new_all, "envelope_sensitivity", "Threshold sensitivity (grey: L = 5/20%, F = 30/70%)",
                 L_list=(5.0, 10.0, 20.0), F_list=(0.3, 0.5, 0.7), legend=True)
    if old is not None:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
        fig_envelope(old, None, "Submitted model", ax=axes[0], legend=False)
        pc = fig_envelope(new, None, "Corrected model", ax=axes[1], legend=False)
        axes[1].set_ylabel("")
        cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
        cb.set_label("Recovered and molten, ≤10% loss (%)", fontsize=7)
        from matplotlib.lines import Line2D
        axes[0].legend(handles=[Line2D([], [], color="k", ls="--", label="Thermal envelope"),
                                Line2D([], [], color="k", ls="-", label="Recovery envelope")],
                       frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2)
        save(fig, "envelope_old_vs_new")

    fig_failure_maps(new_all, "failure_modes_new")

    envelope_table(new_all).to_csv(os.path.join(D, "summary_envelope_sensitivity.csv"), index=False)
    diameter_window(new_all).to_csv(os.path.join(D, "summary_diameter_window_new.csv"), index=False)
    if old is not None:
        diameter_window(old).to_csv(os.path.join(D, "summary_diameter_window_old.csv"), index=False)
    wall_location_table(new_all).to_csv(os.path.join(D, "summary_wall_locations.csv"))

    # 3. carrier flow
    car = {q: pd.read_csv(os.path.join(D, f"carrier_Q{q}.csv")) for q in (1, 2, 3)
           if os.path.exists(os.path.join(D, f"carrier_Q{q}.csv"))}
    if len(car) == 3:
        fig_carrier(car, "carrier_recovery")
        rows = []
        for q, df in car.items():
            f = flags(df)
            for P, g in f.groupby("P"):
                tab = g["group"].value_counts(normalize=True) * 100
                rows.append(dict(slpm=q, P_kW=P, **{k: round(tab.get(k, 0.0), 1) for k, _ in GROUPS}))
        pd.DataFrame(rows).to_csv(os.path.join(D, "summary_carrier.csv"), index=False)



def fig_trajectories(cases, diameters=(50, 100, 150, 200, 250, 300), r0_mm=0.9,
                     name="trajectories"):
    """Trajectories of several diameters over the temperature field, one panel
    per (state, carrier) case. cases = [(state_npz, slpm, title), ...]"""
    import run_particles as R
    from Particle_Solver.particles import PlasmaFields
    from Post_Process.plot_rev2 import load_state, _geometry, GEOM
    plt.rcParams.update({"font.family": "sans-serif"})
    import matplotlib.patheffects as pe
    # light, colour-blind-safe colours with a thin dark edge: visible on both the white (cold)
    # and the black (hot) parts of the greyscale temperature background
    cmap = ["#ff8cc6", "#ffb000", "#7fdcff", "#9be564", "#fff36b", "#ff6b3d"][:len(diameters)]
    edge = [pe.Stroke(linewidth=2.6, foreground="0.15"), pe.Normal()]
    fig, axes = plt.subplots(len(cases), 1, figsize=(6.0, 1.75 * len(cases)), sharex=True,
                             squeeze=False)
    for ax, (npz, slpm, title) in zip(axes[:, 0], cases):
        s = load_state(npz)
        ax.pcolormesh(s["z"] * 1e3, s["r"] * 1e3, np.ma.masked_where(s["solid"], s["T"]).T,
                      cmap="Greys", vmin=300, vmax=11000, shading="nearest")
        _geometry(ax, 1.0, coils=False)
        st = R.make_study({0: npz}, uzp0=R.carrier_velocity(slpm))
        sol = st._make_solver(PlasmaFields.load(npz), store_history=True)
        for dp, c in zip(diameters, cmap):
            p = st._make_particle(dp, r0_mm)
            h = np.asarray(sol.solve(p, max_steps=200000))
            smry = sol.summary(p)
            ax.plot(h[:, 1] * 1e3, h[:, 2] * 1e3, color=c, lw=1.5, label=f"{dp} µm", path_effects=edge)
            melt = np.where(h[:, 7] >= 1.0)[0]
            if melt.size:
                ax.plot(h[melt[0], 1] * 1e3, h[melt[0], 2] * 1e3, marker="*", color=c,
                        ms=7, mec="k", mew=0.4)
            if smry.get("wall_deposited"):
                ax.plot(h[-1, 1] * 1e3, h[-1, 2] * 1e3, marker="X", color=c, ms=6,
                        mec="k", mew=0.4)
        ax.set_xlim(0, GEOM["Lz"] * 1e3)
        ax.set_ylim(0, (GEOM["Lr"] + GEOM["t_wall"]) * 1e3)
        ax.set_ylabel("r (mm)")
        ax.set_title(title, loc="left")
    axes[-1, 0].set_xlabel("z (mm)")
    axes[0, 0].legend(frameon=False, ncol=len(diameters), loc="lower center",
                      bbox_to_anchor=(0.5, 1.12), handlelength=1.2)
    save(fig, name)


if __name__ == "__main__":
    main()
