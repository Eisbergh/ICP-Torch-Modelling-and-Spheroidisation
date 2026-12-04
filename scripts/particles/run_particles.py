"""
Particle studies for the JPhysD revision (Nov 2026), on the new plasma states
in data/plasma_states/.

    python scripts/particles/run_particles.py power  [--powers 2 3 4 ...]
    python scripts/particles/run_particles.py carrier
    python scripts/particles/run_particles.py wall05          # wall restitution 0.5
    python scripts/particles/run_particles.py radiation

Model settings (agreed with the authors):
  * dt = 5e-5 s, z0 = 1 mm (inside the injection probe), Tp0 = 300 K
  * injection velocity = carrier-gas mean velocity of the case (zero slip)
  * wall_mode = "state": particles carrying liquid deposit on contact;
    solid particles rebound with e_n = 0.8, e_t = 1.0 (baseline)
  * heat transfer: integrated mean conductivity + Knudsen correction
  * titanium: NIST-JANAF enthalpy, Tb = 3560 K
Results: data/particle_results/<study>[_<powers>].csv
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import argparse
import json
import os

import numpy as np

from input import torch, parameterfs
from Particle_Solver.particles import ParticleParametricStudy

STATES = "data/plasma_states"
OUT = "data/particle_results"
DIAMETERS = np.arange(20, 401, 10)
RADII = np.linspace(0.1, 1.5, 8)


def state(name):
    return os.path.join(STATES, f"{name}.npz")


def carrier_velocity(slpm):
    return slpm / 1000 / 60 / (np.pi * (torch.Lr_carrier - torch.t_carrier) ** 2)


K_MODE = "integrated"   # set from --k-mode: integrated | local | film


def make_study(cases, uzp0, restitution=0.8, tangential=1.0):
    return ParticleParametricStudy(
        power_cases=cases,
        diameters_um=DIAMETERS,
        radial_positions_mm=RADII,
        torch=torch,
        parameterfs=parameterfs,
        dt=5e-5,
        z0=0.001,
        uzp0=uzp0,
        urp0=0.0,
        Tp0=300.0,
        max_steps=200000,
        wall_mode="state",
        wall_restitution=restitution,
        wall_friction=tangential,
        hot_temperature=8000.0,
        mass_loss_limit_pct=10.0,
        output_dir=OUT,
        heat_transfer_k=K_MODE,
        knudsen_correction=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["power", "carrier", "wall05", "radiation", "spread"])
    ap.add_argument("--powers", type=int, nargs="*", default=None)
    ap.add_argument("--dmin", type=float, default=None, help="smallest diameter (um)")
    ap.add_argument("--dmax", type=float, default=None, help="largest diameter (um)")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--k-mode", default="integrated", choices=["integrated", "local", "film"],
                    help="gas conductivity in the particle Nusselt number")
    args = ap.parse_args()
    global K_MODE, OUT, DIAMETERS
    K_MODE = args.k_mode
    if args.dmin is not None or args.dmax is not None:
        DIAMETERS = np.arange(args.dmin or 20, (args.dmax or 400) + 1, 10)
    if K_MODE != "integrated":
        OUT = os.path.join(OUT, f"k_{K_MODE}")
    os.makedirs(OUT, exist_ok=True)

    if args.study in ("power", "wall05"):
        powers = args.powers or list(range(2, 16))
        if args.study == "wall05" and args.powers is None:
            powers = [5, 10, 15]
        cases = {p: state(f"P{p:02d}_Q1") for p in powers}
        study = make_study(cases, uzp0=carrier_velocity(1.0),
                           restitution=0.5 if args.study == "wall05" else 0.8)
        tag = args.study + ("_" + "_".join(str(p) for p in powers) if args.powers else "") + args.tag
        study.run(filename=f"{tag}.csv")

    elif args.study == "carrier":
        for slpm in (1, 2, 3):
            cases = {p: state(f"P{p:02d}_Q{slpm}") for p in (5, 10)}
            study = make_study(cases, uzp0=carrier_velocity(slpm))
            study.run(filename=f"carrier_Q{slpm}.csv")

    elif args.study == "spread":
        # alternative snapshots of the weakly unsteady 2-3 slpm fields at 5 kW
        for name, slpm in (("P05_Q2_ext", 2), ("P05_Q3b", 3)):
            cases = {5: os.path.join("data/plasma_states_snapshots", f"{name}.npz")}
            study = make_study(cases, uzp0=carrier_velocity(slpm))
            study.run(filename=f"spread_{name}.csv")

    elif args.study == "radiation":
        for f in ("0.5", "2"):
            cases = {p: state(f"P{p:02d}_Q1_rad{f}") for p in (5, 15)}
            study = make_study(cases, uzp0=carrier_velocity(1.0))
            study.run(filename=f"radiation_x{f}.csv")


if __name__ == "__main__":
    main()
