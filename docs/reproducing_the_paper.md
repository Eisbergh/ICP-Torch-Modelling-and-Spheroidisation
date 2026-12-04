# Reproducing the paper

Every command runs from any folder: each script changes to the repository root first. The run times are for
one core of a 2024-era desktop.

There are three levels:

1. **Figures and tables from the stored results** (about 1 min). Nothing is re-solved.
2. **Post-processing that re-reads the stored states** (minutes): EM benchmarks, mesh table, summaries.
3. **Re-solving the plasma and re-running the particle studies** (hours). This writes over the files in
   `data/`, so run it in a copy or use other `--save` names.

## 1. All figures

```bash
python scripts/make_all_figures.py
```

This runs the scripts below and copies the results, numbered as in the paper, to `outputs/paper_figures/`
(PDF + SVG + 600 dpi PNG).

| Paper | File | Made by |
|---|---|---|
| Fig. 1 torch schematic | `fig_schematic` | `scripts/figures/make_schematic_and_mesh_figures.py` |
| Fig. 2 5 kW reference fields | `fig_5kW_reference` | `scripts/figures/make_paper_figures.py reference` |
| Fig. 3 centreline validation | `validation_centreline_paper` | `scripts/validation/centreline_validation.py` |
| Fig. 4 power trends | `fig_power_trends` | `scripts/figures/make_paper_figures.py trends` |
| Fig. 5 T and \|u\| at 2/5/10/15 kW | `fig_power_series_T_U` | `scripts/figures/make_paper_figures.py series` |
| Fig. 6 centreline profiles vs power | `fig_power_series_profiles` | `scripts/figures/make_paper_figures.py series` |
| Fig. 7 particle trajectories | `fig_trajectories` | `scripts/figures/make_paper_figures.py trajectories` |
| Fig. 8 fates vs power | `fig_fates_vs_power` | `scripts/figures/make_paper_figures.py particles` |
| Fig. 9 failure-mode maps | `fig_failure_modes` | `scripts/figures/make_paper_figures.py particles` |
| Fig. 10 thermal and recovery envelopes | `fig_envelopes` | `scripts/figures/make_paper_figures.py particles` |
| Fig. 11 carrier flow, u_z and T at 5 kW | `fig_carrier_5kW_uz_T` | `scripts/figures/make_paper_figures.py series` |
| Fig. 12 recovery vs carrier flow | `fig_carrier_recovery` | `scripts/figures/make_paper_figures.py particles` |
| Fig. A1 E_θ vs Bernardi et al. | `figA_E_bernardi` | `scripts/validation/em_benchmarks.py` |
| Fig. A2 H_z vs Bernardi et al. | `figA_H_bernardi` | `scripts/validation/em_benchmarks.py` |
| Fig. A3 skin-depth test | `figA_skin_depth` | `scripts/validation/em_benchmarks.py` |
| Fig. B1 mesh | `fig_mesh` | `scripts/figures/make_schematic_and_mesh_figures.py` |
| Fig. B2 mesh study profiles | `fig_mesh_profiles` | `scripts/mesh/mesh_study_analysis.py` |
| Letter Fig. R1 submitted vs corrected, centreline | `validation_centreline_letter` | `scripts/validation/centreline_validation.py` |
| Letter Fig. R2 submitted vs corrected, power sweep | `old_vs_new_trends` | `scripts/plasma/compare_submitted_corrected.py` |
| Letter Fig. R3 particle fates, submitted vs corrected | `fates_vs_power_old_new` | `scripts/particles/analyse_particles.py` |

## 2. Tables and numbers in the text

| Paper | Output | Made by |
|---|---|---|
| Table 3, centreline velocity features and RMS differences (section 4.1) | `outputs/validation/centreline_features.csv`, `centreline_temperature_rms.csv` | `scripts/validation/centreline_validation.py` |
| Power sweep: P, T_max, U_max, recirculation, radiated share, Re (sections 2.4 and 4.2) | `data/plasma_states/summary_rev2.csv` | `scripts/plasma/summarise_plasma.py` |
| Particle fates, windows, wall locations, threshold sensitivity, carrier study (sections 4.3-4.5) | `data/particle_results/summary_*.csv` | `scripts/particles/analyse_particles.py` |
| Time-step, Biot and capillary checks (section 4.3.3) | `data/particle_results/checks/*` | `scripts/particles/particle_checks.py timestep`, `... biot` |
| Local vs boundary-layer-mean k (section 4.5) | printed, figures in `outputs/particle_analysis/` | `scripts/particles/compare_k_mode.py` |
| Table A1, EM deviations from Bernardi et al.; skin-depth numbers | `outputs/validation/em_bernardi_deviation.csv`, `em_skin_depth.csv` | `scripts/validation/em_benchmarks.py` |
| Table B1, mesh study | `data/mesh_study/mesh_table.csv` | `scripts/mesh/mesh_study_analysis.py` |
| Convergence numbers (appendix B) | `data/plasma_states/P05_Q1.json`, `P05_Q1_history.csv` | written by `run_plasma.py` |
| Submitted vs corrected code (response letter) | `data/plasma_states/old_vs_new_power_sweep.csv` | `scripts/plasma/compare_submitted_corrected.py` |

The particle checks re-run trajectories (a few minutes each). `compare_k_mode.py` reads
`data/particle_results/k_local/`, which is included.

## 3. Re-solving the plasma

`scripts/plasma/run_plasma.py` runs the solver without the GUI:

```bash
python scripts/plasma/run_plasma.py --load <start state> --save <name> [options]
```

| Option | Meaning | Default |
|---|---|---|
| `--load`, `--load-dir` | initial state | dir `data/plasma_states` |
| `--save`, `--save-dir` | output name and folder | dir `data/plasma_states` |
| `--new-grid` | interpolate the initial state onto a different grid (`ICP_MESH`) | off |
| `--current` | coil current (A) | from the initial state |
| `--target-kw` | adjust the current until the absorbed power is this value: I ← I·√(P_target/P) | off |
| `--power-tol` | relative tolerance of the power target | 0.01 |
| `--carrier-slpm` | carrier-gas flow | 1 |
| `--rad-factor` | multiply the radiation loss | 1 |
| `--update-mag-every` | steps between EM updates | 200 |
| `--window` | steps per convergence check | 2000 |
| `--tol-update`, `--tol-mass`, `--tol-window` | convergence criteria (see below) | 1e-5, 1e-8, 2e-4 |
| `--max-steps`, `--checkpoint-every` | | 200 000, 10 000 |

The run counts as converged when, over the last window, all of these hold:

* the per-step relative update of u_z, u_r, T and ρ is below `--tol-update`;
* the absolute mass residual is below `--tol-mass`;
* the relative change of P, T_max and U_max is below `--tol-window`;
* the power is on target, if a target was given.

The run writes `<name>.npz`, `<name>.json` (summary) and `<name>_history.csv`.

The 22 revision cases were produced by the resumable job chains in `scripts/plasma/run_plasma_chain.py`:

```bash
python scripts/plasma/run_plasma_chain.py A    # 5 kW from the submitted 161 A state, then 6-8, 4-2 kW,
                                               # 2 and 3 slpm at 5 kW, radiation x0.5/x2 at 5 kW
python scripts/plasma/run_plasma_chain.py B    # 10 kW from the submitted 214 A state, then 9, 11-15 kW,
                                               # 2 and 3 slpm at 10 kW, radiation x0.5/x2 at 15 kW
```

Chains C-F only split chains A and B over more cores. Each case takes 10-40 min; the number of steps and the
wall time of every case are in its `.json`. The 2 and 3 slpm cases use the looser criteria
`--tol-update 2e-3 --tol-window 5e-4`, because they settle into a weak limit cycle (section 4.4). The extra
snapshots in `data/plasma_states_snapshots/` sample other phases of that cycle. `P05_Q2_ext` continued `P05_Q2`
for another 80 000 steps. `P05_Q3b` is a second 3 slpm solution, started from `P05_Q2` instead of the chain's
initial state.

Then refresh the summary tables:

```bash
python scripts/plasma/summarise_plasma.py
python scripts/plasma/compare_submitted_corrected.py
```

### Mesh study (appendix B)

The coil current is fixed at the production value of 151 A, starting from the production solution
interpolated onto each grid:

```bash
ICP_MESH=Quatre   python scripts/plasma/run_plasma.py --load P05_Q1 --new-grid --current 151 --save mesh_coarse_88x39 --save-dir data/mesh_study
ICP_MESH=Original python scripts/plasma/run_plasma.py --load P05_Q1 --new-grid --current 151 --save mesh_fine_178x76 --save-dir data/mesh_study
ICP_MESH=Double   python scripts/plasma/run_plasma.py --load P05_Q1 --new-grid --current 151 --save mesh_finest_253x108 --save-dir data/mesh_study
python scripts/mesh/mesh_study_analysis.py
```

The coarse grid met the convergence criteria after 30 000 steps (6 min). The fine grid (92 000 steps,
1 h) and the finest grid (36 000 steps, 48 min) were stopped when the available time ran out. By then, over
the last 8000 steps, the fine-grid P, T_max and U_max varied by less than 0.1%, while the finest grid was
still oscillating slowly by about ±0.5% in U_max. Table B1 therefore gives the fine-grid values averaged over
the last 8000 steps and the finest-grid range over the last 32 000 steps. The stored fine and finest states are
the last checkpoints of these runs, and the step counter in the histories continues from that of `P05_Q1`.

## 4. Re-running the particle studies

```bash
python scripts/particles/run_particles.py power                                # 14 powers, 20-400 um (4368 trajectories, ~12 min)
python scripts/particles/run_particles.py power --dmin 410 --dmax 600 --tag _ext   # 410-600 um extension
python scripts/particles/run_particles.py carrier     # 1/2/3 slpm at 5 and 10 kW
python scripts/particles/run_particles.py wall05      # normal restitution 0.5 at 5, 10, 15 kW
python scripts/particles/run_particles.py radiation   # radiation x0.5 and x2 at 5 and 15 kW
python scripts/particles/run_particles.py spread      # alternative snapshots of the 2-3 slpm fields
python scripts/particles/run_particles.py power --k-mode local      # local-k sensitivity -> k_local/
python scripts/particles/run_particles.py carrier --k-mode local
python scripts/particles/analyse_particles.py
python scripts/particles/particle_checks.py timestep
python scripts/particles/particle_checks.py biot
```

The `state_file` column in the stored particle CSVs still shows the folder names used during the revision
(`saved_states_rev2/…`, `saved_states_check/…`). These now correspond to `data/plasma_states/` and
`data/plasma_states_snapshots/`.

## 5. Validation data

```bash
python scripts/validation/extract_bernardi_em_profiles.py path/to/Bernardi2003_EPJD27_55.pdf
python scripts/validation/em_benchmarks.py
python scripts/validation/validate_magnetic_field.py        # coil-in-air and skin-depth checks after Busse et al. (2021)
```

See [validation.md](validation.md) and [../data/validation/README.md](../data/validation/README.md).
