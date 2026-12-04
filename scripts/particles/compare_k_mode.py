"""
Compare particle results for two ways of evaluating the gas conductivity in the
particle Nusselt number (both with the corrected argon k(T) and the Knudsen
correction):
  integrated : mean of k over the boundary layer, (1/(T-Tp)) * int_Tp^T k dT
  local      : k at the local gas temperature

    python compare_k_mode.py [local]
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

from analyse_particles import (GROUPS, D, diameter_window, fig_envelope,
                                    fig_fate_fractions, flags, save)

mode = sys.argv[1] if len(sys.argv) > 1 else "local"
ALT = os.path.join(D, f"k_{mode}")
labels = {"integrated": "Boundary-layer mean k (baseline)",
          "local": "k at local gas temperature",
          "film": "k at film temperature"}

base = pd.read_csv(os.path.join(D, "power.csv"))
alt = pd.read_csv(os.path.join(ALT, "power.csv"))

# fates vs power
short = dict(zip([g for g, _ in GROUPS], ["recovered", "wall", "upstream", "evaporation", "not_melted"]))
rows = []
for name, df in (("integrated", base), (mode, alt)):
    f = flags(df)
    t = pd.crosstab(f["P"], f["group"], normalize="index").mul(100).round(1)
    t = t.reindex(columns=[g for g, _ in GROUPS], fill_value=0.0).rename(columns=short)
    t.insert(0, "k_mode", name)
    rows.append(t.reset_index())
fates = pd.concat(rows)
fates.to_csv(os.path.join(ALT, "compare_fates.csv"), index=False)

win = diameter_window(base).merge(diameter_window(alt), on="P_kW",
                                  suffixes=("_integrated", f"_{mode}"))
win.to_csv(os.path.join(ALT, "compare_windows.csv"), index=False)

# figure 1: fates
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
fig_fate_fractions(flags(base), labels["integrated"], None, ax=axes[0])
fig_fate_fractions(flags(alt), labels[mode], None, ax=axes[1])
axes[1].set_ylabel("")
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.05, -0.22), ncol=3)
save(fig, f"compare_fates_integrated_vs_{mode}")

# figure 2: envelopes
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
fig_envelope(base, None, labels["integrated"], ax=axes[0], legend=False)
pc = fig_envelope(alt, None, labels[mode], ax=axes[1], legend=False)
axes[1].set_ylabel("")
cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
cb.set_label("Recovered and molten, ≤10% loss (%)", fontsize=7)
from matplotlib.lines import Line2D
axes[0].legend(handles=[Line2D([], [], color="k", ls="--", label="Thermal envelope"),
                        Line2D([], [], color="k", ls="-", label="Recovery envelope")],
               frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2)
save(fig, f"compare_envelope_integrated_vs_{mode}")

# carrier windows
car = []
for q in (1, 2, 3):
    for name, folder in (("integrated", D), (mode, ALT)):
        path = os.path.join(folder, f"carrier_Q{q}.csv")
        if not os.path.exists(path):
            continue
        f = flags(pd.read_csv(path))
        for P, g in f.groupby("P"):
            s = g.groupby("dp0_um")["success"].mean()
            ok = s[s >= 0.5].index
            tab = g["group"].value_counts(normalize=True) * 100
            car.append(dict(k_mode=name, slpm=q, P_kW=P,
                            window_um=f"{ok.min():.0f}–{ok.max():.0f}" if len(ok) else "none",
                            **{short[k]: round(tab.get(k, 0.0), 1) for k, _ in GROUPS}))
pd.DataFrame(car).to_csv(os.path.join(ALT, "compare_carrier.csv"), index=False)

pd.set_option("display.width", 200)
print(fates.to_string(index=False))
print(win.to_string(index=False))
print(pd.DataFrame(car).to_string(index=False))
