# ICP torch modelling and titanium spheroidisation

Python code, results and figure scripts for

> H. J. Greeff, H. Bissett and S. A. Iwarere, *Power-dependent coupling of plasma hydrodynamics and titanium
> particle transport in an RF inductively coupled plasma torch*, Journal of Physics D: Applied Physics
> (manuscript JPhysD-144558, revised version R1, December 2026).

The model couples three parts for a Tekna PL-50 type RF inductively coupled plasma (ICP) torch at 3 MHz:

1. **Electromagnetic field.** The complex vector potential A_θ is solved on the torch grid with the integral
   ("standard", ST) boundary condition of the coil and plasma currents. From it come Joule heating and the
   Lorentz force.
2. **Argon plasma flow.** The model is axisymmetric, laminar and in local thermodynamic equilibrium (LTE).
   It uses variable-density pressure projection on a staggered finite-volume grid and is marched in pseudo-time
   to a steady state.
3. **Titanium particles.** Particles are tracked one way (Lagrangian) through the converged plasma. The model
   includes drag, heating with a boundary-layer-mean conductivity and a Knudsen correction, melting,
   evaporation at the boiling point, and wall deposition or rebound.

Everything needed to reproduce the paper is here: the solver, the 22 converged plasma states, the particle
results and the mesh study. It also has the digitised published data used for validation and one script per
figure and table.

---

## Quick start

```bash
git clone https://github.com/Eisbergh/ICP-Torch-Modelling-and-Spheroidisation.git
cd ICP-Torch-Modelling-and-Spheroidisation
python -m pip install -r requirements.txt

python scripts/make_all_figures.py        # every figure of the paper and the response letter (~1 min)
```

The figures appear in `outputs/paper_figures/` as PDF, SVG and 600 dpi PNG, numbered as in the paper
(`Fig01_…` to `Fig12_…`, `FigA1_…`, `FigB2_…`, `Letter_FigR1_…`). The tables come out as CSV files in
`outputs/validation/` and `data/`. See [docs/reproducing_the_paper.md](docs/reproducing_the_paper.md) for the
command behind every figure and table.

To re-solve the plasma or re-run the particle studies, see the same document:

```bash
# converge the 5 kW plasma again, starting from the stored state (about 10-40 min on one core)
python scripts/plasma/run_plasma.py --load P05_Q1 --save P05_Q1_again --target-kw 5

# particle power study, 14 powers x 39 diameters x 8 release radii (about 12 min)
python scripts/particles/run_particles.py power
```

All scripts can be started from any folder: each one changes to the repository root first.

---

## Repository layout

```
input.py                  torch geometry, mesh choice (env. variable ICP_MESH), coils, solver settings
main.py                   interactive solver with live plots (PySide6 + pyqtgraph)
Fundamental_Methods/      solver: flow_equations.py (flow and energy), magnetic_field.py (EM field),
                          helpers.py (save/load, interpolation), live_simulation_modular.py (GUI)
Parameters/               mesh.py (stretched staggered grid), parameters.py (argon properties),
                          temperature_field.py
Particle_Solver/          particles.py (particle model and parametric study), particle_parameters.py
                          (titanium), particle_postprocessing.py, particle_animation.py
Post_Process/             plot_rev2.py (field plots used in the paper), post_processing.py, plotting_fields.py
scripts/
  plasma/                 run_plasma.py, run_plasma_chain.py, summarise_plasma.py, compare_submitted_corrected.py
  particles/              run_particles.py, analyse_particles.py, particle_checks.py, compare_k_mode.py
  mesh/                   mesh_study_analysis.py
  validation/             centreline_validation.py, em_benchmarks.py, validate_magnetic_field.py,
                          extract_bernardi_em_profiles.py
  figures/                make_paper_figures.py, make_schematic_and_mesh_figures.py
  make_all_figures.py     runs all figure scripts and numbers the figures
data/
  plasma_states/          22 converged plasma solutions (.npz + .json + convergence history)
  plasma_states_snapshots/ extra snapshots of the weakly unsteady 2-3 slpm cases
  mesh_study/             coarse, fine and finest grid solutions at 5 kW, table B1
  particle_results/       all particle trajectories (CSV) and summary tables
  validation/             digitised published profiles (centreline T and u_z; E_θ and H_z)
  submitted_version/      plasma states and particle results of the originally submitted code
outputs/                  everything the scripts write (figures, validation tables)
legacy/                   scripts of the submitted version, kept for reference
docs/                     documentation (below)
```

## Documentation

| Document | Contents |
|---|---|
| [docs/model_and_code.md](docs/model_and_code.md) | The model equations as implemented, the solution algorithm and a map of the code |
| [docs/reproducing_the_paper.md](docs/reproducing_the_paper.md) | Command for every figure, table and data set; how the plasma and particle runs were made |
| [docs/data.md](docs/data.md) | Contents and format of every file in `data/` |
| [docs/code_corrections_2026.md](docs/code_corrections_2026.md) | Errors found in the submitted code and how they were corrected; model changes in the revision |
| [docs/validation.md](docs/validation.md) | Validation and verification: published comparisons, analytic EM tests, mesh study, convergence |
| [docs/known_limitations.md](docs/known_limitations.md) | Assumptions, numerical limitations and open points |
| [docs/revision_log_2026.md](docs/revision_log_2026.md) | What was done during the 2026 revision, in order |
| [data/validation/README.md](data/validation/README.md) | Sources of the digitised published data and how they were obtained |

## Requirements

Python 3.10 or newer with numpy, scipy, pandas and matplotlib. The interactive solver (`main.py`) also needs
PySide6 and pyqtgraph. Extracting curves from the Bernardi et al. PDF needs `pdftocairo` and `pdftotext`
(poppler-utils). The results were produced with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0 and
matplotlib 3.11.

## Citing

If you use this code or data, please cite the paper above (see [CITATION.cff](CITATION.cff)).

## Licence

MIT, see [LICENSE](LICENSE). The digitised curves in `data/validation/` were taken from the cited publications
and remain subject to their authors' and publishers' rights; they are included only so that the comparisons
in the paper can be checked.
