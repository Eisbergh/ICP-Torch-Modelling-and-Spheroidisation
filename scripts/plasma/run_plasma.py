"""
Headless (no GUI) driver for the ICP torch solver.

Runs the same ICPSolver.iterate_once() loop as the Qt viewer in
Fundamental_Methods/live_simulation_modular.py, but from a script, so that
plasma states can be converged unattended. Optionally adjusts the coil current
until a target absorbed power is reached, changes the carrier-gas flow, scales
the radiation loss (sensitivity runs), writes checkpoints and logs the
convergence history.

Usage examples
--------------
    # converge at fixed current, starting from an old state as initial guess
    python scripts/plasma/run_plasma.py --load 161_steady_produc --load-dir data/submitted_version/plasma_states \
        --current 161 --save test_161

    # find the current that gives 5.0 kW absorbed power
    python scripts/plasma/run_plasma.py --load 161_steady_produc --load-dir data/submitted_version/plasma_states \
        --target-kw 5.0 --save P05_Q1

    # 2 slpm carrier gas at 10 kW, radiation x2
    python scripts/plasma/run_plasma.py --load P10_Q1 --target-kw 10 --carrier-slpm 2 \
        --rad-factor 2 --save P10_Q2_rad2

Convergence (all must hold over the last check window, default 2000 steps):
    * per-step relative update of uz, ur, T, rho  < --tol-update
    * mass residual (absolute)                    < --tol-mass
    * relative change of P, T_max and uz_max over the window < --tol-window
    * absorbed power within --power-tol of the target (if a target is set)
"""

from __future__ import annotations
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)

import argparse
import csv
import json
import os
import time

import numpy as np

import input as inp
from Fundamental_Methods.helpers import load, save


def set_coil_current(mag, current):
    """Change the coil-current amplitude and rebuild the constant coil term."""
    mag.Ic = float(current)
    mag._build_b_vector_geometry()


def set_carrier_flow(torch, state, slpm):
    """Change the carrier-gas flow rate [slpm] and the carrier inlet velocity."""
    torch.Q_carrier = float(slpm)
    torch.U_carrier = torch.Q_carrier / 1000 / 60 / (np.pi * (torch.Lr_carrier - torch.t_carrier) ** 2)
    state.U_carrier = torch.U_carrier
    return torch.U_carrier


def set_radiation_factor(state, factor):
    """Scale the radiation loss Q_r(T) by a constant factor (sensitivity runs)."""
    base = inp.parameterfs["Qrf"]
    if factor == 1.0:
        state.Qrf = base
    else:
        state.Qrf = lambda T, _b=base, _f=float(factor): _f * _b(T)


def absorbed_power_kw(state):
    return float(np.sum(state.P * state.grid.volume)) / 1e3


def radiated_power_kw(state):
    g = state.grid
    return float(np.sum(state.Qrf(state.T[1:-1, 1:-1]) * g.volume)) / 1e3


def wall_loss_kw(state):
    if state.q_wall is None:
        return float("nan")
    return float(np.sum(state.q_wall * state.grid.r_area[:, -1])) / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", required=True, help="saved state to start from")
    ap.add_argument("--load-dir", default="data/plasma_states")
    ap.add_argument("--save", required=True, help="name of the saved state")
    ap.add_argument("--save-dir", default="data/plasma_states")
    ap.add_argument("--new-grid", action="store_true",
                    help="interpolate the loaded state onto the current mesh")
    ap.add_argument("--current", type=float, default=None, help="coil current [A]")
    ap.add_argument("--target-kw", type=float, default=None)
    ap.add_argument("--power-tol", type=float, default=0.01)
    ap.add_argument("--carrier-slpm", type=float, default=1.0)
    ap.add_argument("--rad-factor", type=float, default=1.0)
    ap.add_argument("--update-mag-every", type=int, default=200)
    ap.add_argument("--window", type=int, default=2000, help="steps per check window")
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--tol-update", type=float, default=1e-5)
    ap.add_argument("--tol-mass", type=float, default=1e-8)
    ap.add_argument("--tol-window", type=float, default=2e-4)
    ap.add_argument("--checkpoint-every", type=int, default=10000)
    args = ap.parse_args()

    state, solver, mag, torch = inp.state, inp.solver, inp.magclass, inp.torch
    os.makedirs(args.save_dir, exist_ok=True)

    data = load(args.load, directory=args.load_dir)
    state.load_from_dict(data, new_grid=args.new_grid)
    u_c = set_carrier_flow(torch, state, args.carrier_slpm)
    set_radiation_factor(state, args.rad_factor)
    if args.current is not None:
        current = args.current
    elif "coil_current_A" in data:
        current = float(data["coil_current_A"])
    else:
        current = float(inp.IC)
    set_coil_current(mag, current)
    solver.iterate_once(True)
    print(f"Loaded {args.load}; I={current:.2f} A; carrier {args.carrier_slpm} slpm "
          f"({u_c:.3f} m/s); rad x{args.rad_factor}; P={absorbed_power_kw(state):.3f} kW", flush=True)

    log_path = os.path.join(args.save_dir, f"{args.save}_history.csv")
    fh = open(log_path, "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(["step", "I_A", "P_kW", "T_max", "uz_max", "uz_min", "max_update",
                 "mass_abs", "dP_win", "dT_win", "du_win", "wall_s"])

    t0 = time.time()
    total = 0
    converged = False
    prev = None
    since_adjust = 0
    while total < args.max_steps:
        for _ in range(args.window):
            solver.iterate_once(state.step % args.update_mag_every == 0)
        total += args.window
        since_adjust += args.window
        res = solver.residual_history[-1]
        solver.residual_history = solver.residual_history[-5:]   # keep memory flat
        P = absorbed_power_kw(state)
        Tm, um = res["qoi"]["T_max"], res["qoi"]["uz_max"]
        if prev is None:
            dP = dT = du = np.inf
        else:
            dP = abs(P - prev[0]) / max(abs(P), 1e-12)
            dT = abs(Tm - prev[1]) / Tm
            du = abs(um - prev[2]) / max(abs(um), 1e-12)
        prev = (P, Tm, um)
        wr.writerow([state.step, current, P, Tm, um, float(state.uz.min()), res["max_update"],
                     res["mass"]["absolute"], dP, dT, du, time.time() - t0])
        fh.flush()
        print(f"[{args.save}] step={state.step} I={current:.2f} P={P:.3f} Tmax={Tm:.1f} "
              f"uzmax={um:.3f} upd={res['max_update']:.1e} mass={res['mass']['absolute']:.1e} "
              f"dP={dP:.1e} dT={dT:.1e} du={du:.1e} ({time.time() - t0:.0f}s)", flush=True)

        if not np.all(np.isfinite(state.T)):
            print("Non-finite temperature, stopping.", flush=True)
            break

        power_ok = True
        if args.target_kw is not None:
            err = (P - args.target_kw) / args.target_kw
            power_ok = abs(err) < args.power_tol
            # Adjust the current while the power is off target and the field
            # has had at least one window to respond to the last change.
            if not power_ok and since_adjust >= args.window:
                current = current * (args.target_kw / P) ** 0.5
                set_coil_current(mag, current)
                since_adjust = 0
                prev = None
                continue

        if (power_ok and res["max_update"] < args.tol_update
                and res["mass"]["absolute"] < args.tol_mass
                and max(dP, dT, du) < args.tol_window):
            converged = True
            break

        if total % args.checkpoint_every == 0:
            ck = state.as_dict()
            ck.update({"coil_current_A": current, "absorbed_power_kW": P,
                       "carrier_slpm": args.carrier_slpm, "rad_factor": args.rad_factor})
            save(ck, file_name=f"{args.save}_checkpoint", directory=args.save_dir)

    fh.close()
    P = absorbed_power_kw(state)
    res = solver.residual_history[-1]
    summary = {
        "load": args.load, "converged": converged, "steps": total,
        "wall_time_s": time.time() - t0,
        "coil_current_A": current, "absorbed_power_kW": P,
        "radiated_power_kW": radiated_power_kw(state), "wall_loss_kW": wall_loss_kw(state),
        "carrier_slpm": args.carrier_slpm, "carrier_velocity_m_s": u_c,
        "rad_factor": args.rad_factor,
        "T_max": res["qoi"]["T_max"], "uz_max": res["qoi"]["uz_max"],
        "uz_min": float(state.uz.min()),
        "max_update": res["max_update"], "mass_abs": res["mass"]["absolute"],
        "inner_wall_bc": getattr(state, "inner_wall_bc", None),
        "outer_wall_bc": getattr(state, "outer_wall_bc", None),
    }
    print("Finished:", json.dumps(summary), flush=True)
    out = state.as_dict()
    out.update({"coil_current_A": current, "absorbed_power_kW": P,
                "carrier_slpm": args.carrier_slpm, "rad_factor": args.rad_factor})
    save(out, file_name=args.save, directory=args.save_dir)
    with open(os.path.join(args.save_dir, f"{args.save}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
