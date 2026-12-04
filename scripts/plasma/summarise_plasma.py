"""
Summary table of the revision plasma states (data/plasma_states/*.json + .npz):
coil current, absorbed / radiated / wall power, T_max, U_max, recirculation
strength, hot-jet and bulk Reynolds numbers, convergence residuals.

    python scripts/plasma/summarise_plasma.py   ->  data/plasma_states/summary_rev2.csv
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import glob
import json
import os

import numpy as np
import pandas as pd

from Parameters.parameters import rhof, muvf

D = "data/plasma_states"


def reynolds(npz):
    d = np.load(npz)
    T = d["T"][1:-1, 1:-1]
    R = d["R"][1:-1, 1:-1]
    uz = 0.5 * (d["uz"][1:, 1:-1] + d["uz"][:-1, 1:-1])
    ur = 0.5 * (d["ur"][1:-1, 1:] + d["ur"][1:-1, :-1])
    U = np.hypot(uz, ur)
    k = np.unravel_index(np.argmax(U), U.shape)
    hot = R[k[0], :][T[k[0], :] > 8000.0]
    D_hot = 2 * hot.max() if hot.size else np.nan
    Re_jet = rhof(T[k]) * U[k] * D_hot / muvf(T[k])
    return float(Re_jet), float(U[k]), float(D_hot * 1e3), float(T[k])


Z_TIP = 0.0495  # probe and intermediate-tube tips (m)


def recirculation(npz):
    """Recirculation metrics downstream of the probe tip, fluid cells only.

    The stored global uz_min can pick up the antisymmetric ghost value inside
    a solid wall (equal to -U_carrier), so it is not used.  Returns
      eddy_min  : most negative uz for r > 2 mm (wall/annular eddy)
      axis_min  : most negative uz on the axis (carrier-jet reversal)
      z_stag    : first axial position where the on-axis uz becomes negative
                  (NaN if the carrier jet penetrates the whole domain)
    """
    d = np.load(npz)
    uz, Z, R = d["uz"], d["Zuz"], d["Ruz"]
    m = (Z > Z_TIP) & (Z < Z.max() - 1e-3) & (R > 2e-3) & (R < R.max())
    eddy = float(np.where(m, uz, 0.0).min())
    ic = int(np.argmin(np.abs(R[0, :])))
    zl, ul = Z[:, ic], uz[:, ic]
    s = zl > Z_TIP
    neg = np.where(s & (ul < 0))[0]
    z_stag = float(zl[neg[0]] * 1e3) if neg.size else np.nan
    return eddy, float(ul[s].min()), z_stag


rows = []
for js in sorted(glob.glob(os.path.join(D, "*.json"))):
    name = os.path.basename(js)[:-5]
    with open(js) as f:
        s = json.load(f)
    Re_jet, U_at, Dh, T_at = reynolds(os.path.join(D, f"{name}.npz"))
    eddy, axis_min, z_stag = recirculation(os.path.join(D, f"{name}.npz"))
    rows.append({
        "case": name,
        "carrier_slpm": s["carrier_slpm"],
        "rad_factor": s["rad_factor"],
        "I_A": s["coil_current_A"],
        "P_abs_kW": s["absorbed_power_kW"],
        "P_rad_kW": s["radiated_power_kW"],
        "P_rad_pct": 100 * s["radiated_power_kW"] / s["absorbed_power_kW"],
        "P_wall_outer_kW": s["wall_loss_kW"],
        "T_max_K": s["T_max"],
        "uz_max_m_s": s["uz_max"],
        "uz_eddy_min_m_s": eddy,
        "uz_axis_min_m_s": axis_min,
        "z_axis_stagnation_mm": z_stag,
        "Re_hot_jet": Re_jet,
        "D_hot_mm": Dh,
        "converged": s["converged"],
        "steps": s["steps"],
        "max_update": s["max_update"],
        "mass_abs": s["mass_abs"],
    })

df = pd.DataFrame(rows).sort_values(["rad_factor", "carrier_slpm", "P_abs_kW"])
df.to_csv(os.path.join(D, "summary_rev2.csv"), index=False)
with pd.option_context("display.width", 220, "display.max_columns", 30):
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
