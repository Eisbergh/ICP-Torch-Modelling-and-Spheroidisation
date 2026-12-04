"""
Numerical and physical checks for the revision particle model (§4.3.1):

    python scripts/particles/particle_checks.py timestep   -> data/particle_results/checks/timestep.csv (+ summary)
    python scripts/particles/particle_checks.py biot       -> data/particle_results/checks/biot_capillary.csv (+ summary)

timestep : dt = 2e-4 ... 1.25e-5 s for 2/5/10/15 kW (1 slpm) and 5 kW at 3 slpm,
           diameters 50/100/200/300/400/500 um, r0 = 0.1/0.9/1.5 mm.
           Compared with the finest step (1.25e-5 s).
biot     : every trajectory of the power sweep (2-15 kW, 20-600 um, 8 radii, 1 slpm)
           plus 2 and 3 slpm at 5 and 10 kW, with full histories.
           Bi = h (dp/6) / k_p with k_p = 19.4 W/m/K (lowest recommended value for solid Ti, at 600-700 K;
           Ho, Powell & Liley 1972).
           Capillary relaxation time tau = sqrt(rho_l d^3 / gamma), rho_l = 4110 kg/m3 (liquid Ti about 200 K above
           the melting point, Paradis & Rhim 2000), gamma = 1.557 N/m (liquid Ti at the melting
           point, Paradis, Ishikawa & Yoda 2002);
           a recovered particle passes if it stays fully molten for >= tau after
           complete melting.
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import os
import sys
import time

import numpy as np
import pandas as pd

import run_particles as R
from Particle_Solver.particles import PlasmaFields

OUT = os.path.join(R.OUT, "checks")
KP = 19.4
RHO_L = 4110.0
GAMMA = 1.557


def tau_cap(d):
    return np.sqrt(RHO_L * d ** 3 / GAMMA)


def make(npz, slpm, dt):
    st = R.make_study({0: npz}, uzp0=R.carrier_velocity(slpm))
    st.dt = dt
    sol = st._make_solver(PlasmaFields.load(npz), store_history=True)
    return st, sol


def timestep():
    dts = [2e-4, 1e-4, 5e-5, 2.5e-5, 1.25e-5]
    cases = [(f"P{p:02d}_Q1", 1) for p in (2, 5, 10, 15)] + [("P05_Q3", 3)]
    rows = []
    for name, slpm in cases:
        npz = R.state(name)
        for dt in dts:
            st, sol = make(npz, slpm, dt)
            for d in (50, 100, 200, 300, 400, 500):
                for r0 in (0.1, 0.9, 1.5):
                    p = st._make_particle(d, r0)
                    sol.solve(p, max_steps=int(4.0 / dt))
                    s = sol.summary(p)
                    rows.append(dict(case=name, slpm=slpm, dt=dt, dp0_um=d, r0_mm=r0,
                                     outcome=st._classify(s),
                                     mass_loss_pct=s["mass_loss_pct"],
                                     t_full_melt_ms=np.nan if s["t_full_melt_s"] is None else 1e3 * s["t_full_melt_s"],
                                     residence_ms=1e3 * s["residence_time_s"],
                                     Tp_max_K=s["Tp_max_K"]))
            print(name, dt, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "timestep.csv"), index=False)

    key = ["case", "dp0_um", "r0_mm"]
    out = []
    for ref_dt, cmp_dts in ((1.25e-5, dts[:-1]), (2.5e-5, [5e-5])):
        ref = df[df.dt == ref_dt].set_index(key)
        for dt in cmp_dts:
            c = df[df.dt == dt].set_index(key).loc[ref.index]
            both = c["t_full_melt_ms"].notna() & ref["t_full_melt_ms"].notna()
            out.append(dict(
                reference_dt=ref_dt, dt=dt, n=len(c),
                fate_changes=int((c["outcome"] != ref["outcome"]).sum()),
                max_d_mass_loss_pp=float((c["mass_loss_pct"] - ref["mass_loss_pct"]).abs().max()),
                median_d_mass_loss_pp=float((c["mass_loss_pct"] - ref["mass_loss_pct"]).abs().median()),
                max_d_full_melt_ms=float((c["t_full_melt_ms"] - ref["t_full_melt_ms"])[both].abs().max()),
                max_d_residence_pct=float(((c["residence_ms"] - ref["residence_ms"]).abs()
                                           / ref["residence_ms"] * 100).max()),
                median_d_residence_pct=float(((c["residence_ms"] - ref["residence_ms"]).abs()
                                              / ref["residence_ms"] * 100).median()),
            ))
    summ = pd.DataFrame(out)
    summ.to_csv(os.path.join(OUT, "timestep_summary.csv"), index=False)
    # list the trajectories whose fate changes at the production step
    ref = df[df.dt == 1.25e-5].set_index(key)
    c = df[df.dt == 5e-5].set_index(key).loc[ref.index]
    m = c["outcome"].values != ref["outcome"].values
    flips = c[m].copy()
    flips["ref_outcome"] = ref["outcome"].values[m]
    flips.to_csv(os.path.join(OUT, "timestep_fate_changes_5e-5.csv"))
    pd.set_option("display.width", 220)
    print(summ.to_string(index=False))
    print(flips[["outcome", "ref_outcome", "mass_loss_pct"]].to_string())


def biot():
    runs = [(f"P{p:02d}_Q1", 1, p) for p in range(2, 16)] + \
           [(f"P{p:02d}_Q{q}", q, p) for q in (2, 3) for p in (5, 10)]
    diam = np.arange(20, 601, 10)
    rows = []
    t0 = time.time()
    for name, slpm, P in runs:
        st, sol = make(R.state(name), slpm, 5e-5)
        for d in diam:
            for r0 in R.RADII:
                p = st._make_particle(d, r0)
                h = np.asarray(sol.solve(p, max_steps=200000))
                s = sol.summary(p)
                hc, dp = h[:, 17], h[:, 6]
                ok = np.isfinite(hc)
                bi = float(np.max(hc[ok] * dp[ok] / 6.0 / KP)) if ok.any() else np.nan
                t_fm = s["t_full_melt_s"]
                t_molten = np.nan
                if t_fm is not None:
                    after = h[:, 0] >= t_fm
                    resol = np.where(after & (h[:, 7] < 1.0))[0]
                    t_end = h[resol[0], 0] if resol.size else h[-1, 0]
                    t_molten = t_end - t_fm
                    d_fm = np.interp(t_fm, h[:, 0], h[:, 6])
                rows.append(dict(case=name, slpm=slpm, P_kW=P, dp0_um=d, r0_mm=r0,
                                 outcome=st._classify(s), Bi_max=bi,
                                 t_molten_after_full_melt_ms=1e3 * t_molten,
                                 tau_cap_ms=1e3 * tau_cap(d_fm) if t_fm is not None else np.nan))
        print(name, "done", f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["capillary_ok"] = df["t_molten_after_full_melt_ms"] >= df["tau_cap_ms"]
    df.to_csv(os.path.join(OUT, "biot_capillary.csv"), index=False)

    pick = [20, 50, 100, 150, 200, 300, 400, 500, 600]
    bi = df[df.dp0_um.isin(pick)].groupby("dp0_um")["Bi_max"].max()
    succ = df[df.outcome == "successful"]
    cap = dict(n_successful=len(succ), n_capillary_ok=int(succ["capillary_ok"].sum()),
               pct=100 * succ["capillary_ok"].mean(),
               min_ratio=float((succ["t_molten_after_full_melt_ms"] / succ["tau_cap_ms"]).min()),
               overall_Bi_max=float(df["Bi_max"].max()))
    bi.to_csv(os.path.join(OUT, "biot_by_diameter.csv"))
    pd.Series(cap).to_csv(os.path.join(OUT, "capillary_summary.csv"))
    print(bi.to_string())
    print(cap)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"timestep": timestep, "biot": biot}[sys.argv[1]]()
