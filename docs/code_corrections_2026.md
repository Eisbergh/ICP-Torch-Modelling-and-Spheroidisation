# Code corrections and model changes (2026 revision)

The code was audited line by line during the revision of the paper in November-December 2026. Four errors
were found that affect the results of the originally submitted manuscript. All four are corrected in this
repository. All plasma and particle results were then recomputed: the 22 plasma states in `data/plasma_states/`
and every file in `data/particle_results/`.

The results of the submitted code are kept in `data/submitted_version/` for comparison, and the scripts that
produced them are in `legacy/`. `scripts/plasma/compare_submitted_corrected.py` and
`scripts/validation/centreline_validation.py` compare the two versions directly.

## Errors corrected

### 1. Thermal conductivity of argon (`Parameters/parameters.py`, `kf`)

The piecewise polynomial for k(T) was evaluated on temperature arrays that did not match, and the pieces were
then mapped onto a third temperature axis. As a result, k was too low by a factor of 1.5 at 5000 K, 2.4 at
8000 K and 4.3 at 10 000 K (0.162 instead of 0.694 W m⁻¹ K⁻¹). k enters the plasma energy equation and the
particle heat transfer.

Check: at 300, 1000 and 2000 K the corrected function agrees with Chapman-Enskog kinetic theory for neutral
argon. The old function was below the neutral-atom value at every T ≥ 1000 K.

### 2. Shear stress counted twice (`Fundamental_Methods/flow_equations.py`)

In the z-momentum equation the term μ ∂u_z/∂r on the radial faces was included both in the power-law
coefficients and again in the explicit source `diff_source`. The r-momentum equation had the same error with
μ ∂u_r/∂z on the axial faces. The effective shear viscosity was therefore up to twice the physical value where
convection is weak, which includes most of the hot plasma. The duplicate source terms were removed.

### 3. Mass leak at the tube tips (`flow_equations.py`, `_apply_ur_vertical_wall_antisym`)

The radial range of the boundary routine for vertical wall faces was inclusive at both ends. It therefore
overwrote the radial velocity on the real wall faces at the tips of the injection probe and the intermediate
tube, so mass could pass through the tips. After the correction the absolute mass residual of a converged
solution fell from about 1e-6 to about 1e-10.

### 4. Particle drag integration (`Particle_Solver/particles.py`, `update_velocity`)

The explicit Euler update of the particle velocity was unstable when the particle response time fell below the
time step. This happens for the 1-2 µm residues of strongly evaporating particles, which then "flew" to the
walls. The update is now semi-implicit (linearised backward Euler), which is unconditionally stable and equal
to explicit Euler when Δt ≪ response time. In the corrected model this affected about 7% of the trajectories,
all with more than 99.85% mass loss. It changed their classification (evaporated instead of wall deposit) but
not the recovered fractions.

## Model changes in the revision

These are modelling choices, not errors. Each one is described in the paper.

| Change | Where | Reason |
|---|---|---|
| All walls at 300 K at the wall **surface**, through a face-distance conductance; before, 300 K sat half a cell inside the wall | `apply_temperature_boundaries`; options `outer_wall_bc`, `probe_wall_bc`, `intermediate_tube_bc` | consistent with Busse et al. (2021) and Seya et al. (2022). An adiabatic intermediate tube gives the same P, T_max and U_max at 5 kW |
| −(2/3)μ∇·u not discretised: it is a gradient and is absorbed into the modified pressure | paper, section 2.1 | no code change |
| Radiation: Miller and Ayen (1969) net-loss correlation kept; source and validity stated; ×0.5 and ×2 sensitivity runs | `Qrf`; `--rad-factor` | referee comment R2.4c |
| Particle heat transfer with the boundary-layer-mean conductivity k̄ = ∫k dT/(T − T_p) and the Chen-Pfender Knudsen correction | `ParticleSolver.k_heat_transfer`, `knudsen_factor` | standard practice; local k kept as a sensitivity (`--k-mode local`) |
| Titanium properties from NIST-JANAF (α→β at 1166 K, liquid C_p 47.237 J mol⁻¹ K⁻¹), T_b = 3560 K; evaporation only at T_b | `Particle_Solver/particle_parameters.py`, `particles.py` | |
| Overshoot limiter: one step cannot heat or cool a particle past the local gas temperature | `update_temperature` | removed negative particle temperatures near cold walls |
| Wall model `"state"`: molten particles deposit; solid particles rebound with e_n = 0.8 and e_t = 1.0; e_n = 0.5 sensitivity | `ParticleSolver`, `wall_mode` | R2.4d; Sommerfeld and Huber (1999) |
| The injection-velocity study (0.1/1.84/11 m s⁻¹ at fixed 1 slpm) replaced by a carrier-flow study (1/2/3 slpm, plasma re-solved for each flow, particles at the carrier velocity) | `run_plasma.py --carrier-slpm`, `run_particles.py carrier` | R3.1: the old velocities had no physical implementation |
| Headless solver with automatic power targeting and explicit convergence criteria | `scripts/plasma/run_plasma.py` | replaces manual GUI runs |

## Effect on the results

| Quantity (1 slpm, 2 → 15 kW) | Submitted code | Corrected code |
|---|---|---|
| T_max | 9941 → 10 836 K | 9749 → 10 443 K |
| U_max | 7.8 → 27.0 m s⁻¹ | 11.1 → 25.6 m s⁻¹ |
| Coil current for 5 kW | 161 A | 151 A |
| Centreline u_z vs Busse et al. (5 kW), RMS over 55-200 mm | 3.3 m s⁻¹ | 0.49 m s⁻¹ |

The qualitative temperature and velocity trends with power are unchanged. The main change in the particle
conclusions is that, at 1 slpm, an on-axis reverse flow downstream of the probe throws back about 40-230 µm
particles that have melted (50-180 µm at 3 kW), and these deposit on the probe and the intermediate tube. The carrier-gas flow, not
the power, controls recovery. See the paper and the response letter.

## Added for verification (production results unchanged)

* `ElectroMagnetic.magnetic_vector_solver_direct`: direct solution of the field equation with the integral
  boundary condition. It is needed for the uniform-conductivity skin-depth benchmark, where the production
  fixed-point iteration diverges (|H| grew to about 1e100). In the plasma states the
  conducting region is separated from the boundary by cold gas and the iteration converges; for the 5 kW state
  the direct solution agrees with the stored field to a relative difference of 1e-7.
* `ElectroMagnetic.BzBr_nonuniform`: second-order derivatives on the stretched grid, for field diagnostics.
  See [known_limitations.md](known_limitations.md) for why the production `BzBr` is kept.
* `input.py`: grid selection through the environment variable `ICP_MESH`.
