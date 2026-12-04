"""
Resumable runner for the revision plasma cases (Nov 2026).

    python run_chain.py A      # or B

Each job is skipped when its final <name>.json exists in data/plasma_states.
An interrupted job restarts from <name>_checkpoint.npz (which stores the coil
current), otherwise from its listed starting state.
"""

import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import os
import subprocess
import sys

D = "data/plasma_states"

# Higher carrier flows give a weakly oscillating recirculation: accept
# convergence on the integrated quantities (P, T_max, uz_max over a window)
# and the mass residual; the per-step update stays ~3e-4.
OSC = ["--tol-update", "2e-3", "--tol-window", "5e-4"]

CHAINS = {
    "A": [
        ("P05_Q1", "161_steady_produc", "data/submitted_version/plasma_states", ["--current", "155.5", "--target-kw", "5"]),
        ("P06_Q1", "P05_Q1", D, ["--target-kw", "6"]),
        ("P07_Q1", "P06_Q1", D, ["--target-kw", "7"]),
        ("P08_Q1", "P07_Q1", D, ["--target-kw", "8"]),
        ("P04_Q1", "P05_Q1", D, ["--target-kw", "4"]),
        ("P03_Q1", "P04_Q1", D, ["--target-kw", "3"]),
        ("P02_Q1", "P03_Q1", D, ["--target-kw", "2"]),
        ("P05_Q2", "P05_Q1", D, ["--target-kw", "5", "--carrier-slpm", "2"] + OSC),
        ("P05_Q3", "P05_Q2", D, ["--target-kw", "5", "--carrier-slpm", "3"] + OSC),
        ("P05_Q1_rad0.5", "P05_Q1", D, ["--target-kw", "5", "--rad-factor", "0.5"]),
        ("P05_Q1_rad2", "P05_Q1", D, ["--target-kw", "5", "--rad-factor", "2"]),
    ],
    # C: picks up the 5 kW radiation cases from the end of chain A (reverse
    # order) once chain B has finished, so both cores stay busy.
    "C": [
        ("P05_Q1_rad2", "P05_Q1", D, ["--target-kw", "5", "--rad-factor", "2"]),
        ("P05_Q1_rad0.5", "P05_Q1", D, ["--target-kw", "5", "--rad-factor", "0.5"]),
    ],
    # D: 3 slpm at 5 kW started from the 1 slpm field, in parallel with chain A.
    "D": [
        ("P05_Q3", "P05_Q1", D, ["--target-kw", "5", "--carrier-slpm", "3"] + OSC),
    ],
    # E/F: the last two cases split so they run in parallel.
    "E": [
        ("P02_Q1", "P03_Q1", D, ["--target-kw", "2"]),
    ],
    "F": [
        ("P05_Q2", "P05_Q1", D, ["--target-kw", "5", "--carrier-slpm", "2"] + OSC),
    ],
    "B": [
        ("P10_Q1", "214_steady", "data/submitted_version/plasma_states", ["--current", "190", "--target-kw", "10"]),
        ("P09_Q1", "P10_Q1", D, ["--target-kw", "9"]),
        ("P11_Q1", "P10_Q1", D, ["--target-kw", "11"]),
        ("P12_Q1", "P11_Q1", D, ["--target-kw", "12"]),
        ("P13_Q1", "P12_Q1", D, ["--target-kw", "13"]),
        ("P14_Q1", "P13_Q1", D, ["--target-kw", "14"]),
        ("P15_Q1", "P14_Q1", D, ["--target-kw", "15"]),
        ("P10_Q2", "P10_Q1", D, ["--target-kw", "10", "--carrier-slpm", "2"] + OSC),
        ("P10_Q3", "P10_Q2", D, ["--target-kw", "10", "--carrier-slpm", "3"] + OSC),
        ("P15_Q1_rad0.5", "P15_Q1", D, ["--target-kw", "15", "--rad-factor", "0.5"]),
        ("P15_Q1_rad2", "P15_Q1", D, ["--target-kw", "15", "--rad-factor", "2"]),
    ],
}


def strip_current(args):
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--current":
            skip = True
            continue
        out.append(a)
    return out


def main(chain):
    os.makedirs(os.path.join(D, "logs"), exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    for name, load, load_dir, extra in CHAINS[chain]:
        if os.path.exists(os.path.join(D, f"{name}.json")):
            continue
        ck = os.path.join(D, f"{name}_checkpoint.npz")
        if os.path.exists(ck):
            load, load_dir, extra = f"{name}_checkpoint", D, strip_current(extra)
        cmd = [sys.executable, str(_ROOT / "scripts" / "plasma" / "run_plasma.py"), "--save", name,
               "--load", load, "--load-dir", load_dir] + extra
        with open(os.path.join(D, "logs", f"{name}.log"), "a") as log:
            log.write("CMD " + " ".join(cmd) + "\n")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, env=env)
            for line in p.stdout:
                if line.startswith(("[", "Loaded", "Finished", "Non-finite", "Traceback",
                                    "  File", "Error")) or "Error" in line:
                    log.write(line)
                    log.flush()
            p.wait()
            log.write(f"EXIT {p.returncode}\n")
    open(os.path.join(D, "logs", f"chain{chain}.done"), "w").write("done\n")


if __name__ == "__main__":
    main(sys.argv[1])
