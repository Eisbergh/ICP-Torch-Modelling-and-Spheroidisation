# Data

All results behind the paper are stored in `data/`, 50 MB in total. Scripts read from here and write
figures and derived tables to `outputs/`. Two kinds of summary table sit next to the data they summarise:
`data/plasma_states/summary_rev2.csv` and `data/particle_results/summary_*.csv`.

## `data/plasma_states/`: converged plasma solutions of the corrected code

Case names are `P<power kW>_Q<carrier slpm>[_rad<factor>]`:

| Cases | Power | Carrier | Radiation |
|---|---|---|---|
| `P02_Q1` … `P15_Q1` (14) | 2, 3, … 15 kW | 1 slpm | ×1 |
| `P05_Q2`, `P05_Q3`, `P10_Q2`, `P10_Q3` | 5, 10 kW | 2, 3 slpm | ×1 |
| `P05_Q1_rad0.5`, `P05_Q1_rad2`, `P15_Q1_rad0.5`, `P15_Q1_rad2` | 5, 15 kW | 1 slpm | ×0.5, ×2 |

Each case has three files.

**`<case>.npz`** is the full solver state, read with `numpy.load`. Arrays include ghost cells where noted.

| Key | Shape (production grid) | Meaning |
|---|---|---|
| `T`, `rho`, `p` | (128, 54) | temperature (K), density (kg m⁻³), last pressure-correction increment (Pa; not the pressure, do not plot) |
| `uz` | (127, 54) | axial velocity on axial faces (m s⁻¹) |
| `ur` | (128, 53) | radial velocity on radial faces (m s⁻¹) |
| `Z`, `R`; `Zuz`, `Ruz`; `Zur`, `Rur` | | coordinates of cell centres, u_z faces and u_r faces (m) |
| `A`, `E`, `Hz`, `Hr` | (126, 52) complex | vector potential, E_θ, H_z, H_r (production `BzBr` stencil), complex amplitudes |
| `P`, `Fz`, `Fr` | (126, 52) | Joule heating (W m⁻³), Lorentz force (N m⁻³) |
| `volume`, `*_area*` | | cell volumes and face areas (annular, m³ and m²) |
| `div` | (126, 52) | mass imbalance per cell |
| `step`, `time`, `dt` | scalars | pseudo-time step counter, pseudo-time, last step |
| `coil_current_A`, `absorbed_power_kW`, `carrier_slpm`, `rad_factor` | scalars | run settings |

Cell-centred fields without ghost cells: `Post_Process.plot_rev2.load_state(path)`, or
`Particle_Solver.particles.PlasmaFields.load(path)`. The absorbed power is `sum(P * volume)`.

**`<case>.json`** is the run summary: initial state, convergence flag, steps, wall time, current, absorbed,
radiated and wall-loss power, T_max, U_max, final residuals and wall boundary conditions.

**`<case>_history.csv`** has one row per 2000-step window: step, current, P, T_max, u_z max/min, field
update, mass residual, and window changes of P, T_max and U_max.

Two more tables are stored here:

* `summary_rev2.csv`: one row per case (power split, T_max, U_max, recirculation metrics, Re). Written by
  `scripts/plasma/summarise_plasma.py`.
* `old_vs_new_power_sweep.csv`: 1 slpm power sweep of the submitted and corrected codes. Written by
  `scripts/plasma/compare_submitted_corrected.py`.

## `data/plasma_states_snapshots/`

`P05_Q2_ext` and `P05_Q3b` are other phases of the weak limit cycle at 2 and 3 slpm (5 kW). They were used to
show that the particle results do not depend on the snapshot (`run_particles.py spread`).

## `data/mesh_study/`

* `mesh_coarse_88x39`, `mesh_fine_178x76` and `mesh_finest_253x108`: npz states and run histories (json for
  the coarse grid). The production grid is `data/plasma_states/P05_Q1`.
* `mesh_table.csv`: table B1.

## `data/particle_results/`: titanium particle trajectories of the corrected code

There is one row per trajectory. Main columns:

* `power_kW`, `state_file`, `dp0_um`, `r0_mm`, `z0_mm`, `uzp0_m_s`, `dt_s`
* `fate`: `outlet`, `wall_hit`, `upstream_escape`, `fully_evaporated` or `max_steps`
* melting: `x_final`, `fully_melted`, and the times and positions of melt start, full melt and boiling
* `mass_loss_pct`, residence time, maximum particle and gas temperature
* wall hit: location and wall name

The `state_file` column shows the folder names used during the revision: `saved_states_rev2/` is now
`data/plasma_states/` and `saved_states_check/` is `data/plasma_states_snapshots/`.

| File | Study | Rows |
|---|---|--:|
| `power.csv` | 14 powers × 39 diameters (20-400 µm) × 8 release radii, 1 slpm | 4368 |
| `power_ext.csv` | same, 410-600 µm | 2240 |
| `carrier_Q1.csv`, `carrier_Q2.csv`, `carrier_Q3.csv` | 5 and 10 kW at 1, 2, 3 slpm | 624 each |
| `wall05.csv` | normal restitution 0.5 at 5, 10, 15 kW | 936 |
| `radiation_x0.5.csv`, `radiation_x2.csv` | 5 and 15 kW with radiation ×0.5 / ×2 | 624 each |
| `spread_P05_Q2_ext.csv`, `spread_P05_Q3b.csv` | alternative 2/3 slpm snapshots | 312 each |
| `k_local/*.csv` | power and carrier studies with the local (not boundary-layer-mean) gas conductivity | |
| `checks/timestep.csv`, `checks/biot_capillary.csv` | time-step and Biot/capillary checks | |
| `summary_*.csv` | fate fractions, diameter windows, wall-hit locations, envelope sensitivity, carrier study | |

## `data/validation/`

Published profiles used for validation. See [../data/validation/README.md](../data/validation/README.md).

## `data/submitted_version/`

Results of the code as originally submitted, before the corrections of
[code_corrections_2026.md](code_corrections_2026.md). They are kept for comparison only.

* `plasma_states/<I>_steady.npz`: 1 slpm states at coil currents of 120-260 A (about 2-15 kW). The 5 kW
  state is `161_steady_produc.npz`. These are also the initial guesses for the revision runs.
* `particle_results.csv`: the submitted particle power study.
