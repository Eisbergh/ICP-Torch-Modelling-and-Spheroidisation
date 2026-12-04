# Model and code

This page describes what the code solves and where each part lives. The equations are written out in full in
sections 2-3 and appendices A-B of the paper. The section numbers below refer to the revised manuscript (R1).

## Geometry and operating point (`input.py`)

Tekna PL-50 type torch, axisymmetric, 200 mm long, confinement-tube inner radius 25 mm.

| Item | Value |
|---|---|
| Injection probe (carrier tube) | inner radius 1.7 mm, wall 2.0 mm, ends at z = 50 mm |
| Intermediate tube | inner radius 18.8 mm, wall 2.2 mm, ends at z = 50 mm |
| Confinement tube | inner radius 25 mm, wall 3.5 mm |
| Coil | 3 turns at z = 63, 92 and 121 mm, r = 33 mm, 3 MHz |
| Argon flows (reference) | carrier 1 slpm, plasma (central) gas 3 slpm, sheath 31 slpm |
| Walls | 300 K at the wall surface (all tubes) |

The mesh is chosen with the environment variable `ICP_MESH` (default `Produc`, the production grid of
126 × 52 cells). The mesh study used `Quatre` (88 × 39), `Original` (178 × 76) and `Double` (253 × 108).
`Half` is identical to `Produc`.

```bash
ICP_MESH=Double python scripts/plasma/run_plasma.py ...
```

Importing `input.py` builds the grid, the electromagnetic solver (`magclass`), the flow state (`state`) and the
flow solver (`solver`).

## Gas properties (`Parameters/parameters.py`)

Argon at atmospheric pressure in LTE, all functions of temperature:

| Function | Quantity |
|---|---|
| `rhof`, `EquationOfState` | density |
| `Cpf`, `hf`, `tempf` | specific heat, enthalpy, temperature from enthalpy |
| `kf` | thermal conductivity (corrected in 2026, see code_corrections_2026.md) |
| `muvf` | viscosity |
| `sigmaf` | electrical conductivity |
| `Qrf` | net radiation loss, Miller and Ayen (1969): Q_r = 5600 (T − 9500) + 181 (T − 9500)², zero below 9500 K |

## Electromagnetic field (`Fundamental_Methods/magnetic_field.py`, class `ElectroMagnetic`)

The complex amplitude of the azimuthal vector potential A_θ satisfies a diffusion-type equation with the
conductivity σ(T). It is discretised with a five-point finite-difference stencil on the cell-centre grid and
solved with a sparse LU factorisation (`matrix_setup`, `magnetic_vector_solver`).

On the domain boundary A_θ is the sum of the coil field and the field of the induced plasma currents. This is
the integral (standard, ST) boundary condition with complete elliptic integrals; see appendix A and
equations (A.1)-(A.5). The boundary values depend on the interior solution. In production they are therefore
updated by fixed-point iteration: 7 iterations per update, under-relaxation α_A = 0.8.

From A_θ the code computes:

* `Electric_Field`: E_θ = −iωA_θ.
* `BzBr`: B_z and B_r. Production stencil; see [known_limitations.md](known_limitations.md).
* `FzFrP`: Lorentz force components F_z = −½σ Re(E B_r*) and F_r = ½σ Re(E B_z*), and Joule heating
  Q_J = ½σ|E|².

The electromagnetic field is updated every 200 pseudo-time steps (`--update-mag-every`).

Two methods were added in 2026 for verification. The production runs do not use them.

* `magnetic_vector_solver_direct`: solves the field equation and the integral boundary condition together,
  without iteration. The boundary values are eliminated with the Woodbury identity: one sparse LU, one
  back-substitution per boundary node and one dense solve. This method gives the same field as the iteration
  when the iteration converges (relative difference 1e-7 for the 5 kW state). It also works when the
  iteration diverges, which happens when the conductor reaches the domain boundary, as in the skin-depth test.
* `BzBr_nonuniform`: B_z and B_r with derivatives that are exact for quadratics on the stretched grid.

## Flow and energy (`Fundamental_Methods/flow_equations.py`)

* `ICPState` holds the fields on the staggered grid: T, ρ and p at cell centres, u_z and u_r at faces. It
  also applies the boundary conditions, computes the time step and builds the pressure Poisson matrix.
* `ICPSolver.iterate_once` advances one pseudo-time step:
  1. Optionally update the electromagnetic field: Q_J, F_z, F_r.
  2. Explicit enthalpy update with the power-law scheme (`energy_s`). Sources: Joule heating minus radiation.
  3. Explicit momentum predictor without the pressure gradient (`z_momentum_s`, `r_momentum_s`). Sources:
     Lorentz force.
  4. Ten passes of the variable-density pressure-correction equation and velocity correction
     (`pressure_correction_iterate`).
  5. Under-relaxation: α = 0.6 for velocity, α_T = 0.6 for temperature.
  6. Residuals (`calculate_residuals`).
* The pseudo-time step is limited by the advective, viscous and thermal-diffusion restrictions with
  C = 1.5 (`compute_dt`).
* The −(2/3)μ∇·u term is not discretised separately. With ρ = ρ(T) at fixed thermodynamic pressure it is a
  pure gradient, so it is absorbed into the modified pressure (section 2.1).

Converged states are saved as `.npz` (`Fundamental_Methods/helpers.save`), together with a `.json` summary and
a `_history.csv` convergence log written by `scripts/plasma/run_plasma.py`.

## Particles (`Particle_Solver/particles.py`)

* `PlasmaFields.load` reads a converged state and gives cell-centred T, u_z, u_r, ρ and μ with bilinear
  interpolation.
* `ParticleSolver` advances one titanium particle:
  * **Drag:** piecewise sphere drag correlation (`Cd`: 24/Re at low Re, corrected forms above) with gas
    properties at the local temperature, plus buoyancy-corrected gravity. Semi-implicit velocity update
    (unconditionally stable; see corrections).
  * **Heat transfer:** Nu = 2 + 0.515 Re^0.5. The conductivity is the boundary-layer mean
    k̄ = ∫k dT / (T − T_p), times the Chen-Pfender Knudsen factor with accommodation coefficient 0.8.
    Radiation is included with emissivity 0.45.
  * **Energy:** enthalpy-based solid heating (NIST-JANAF Ti, α→β at 1166 K), melting at T_m with liquid
    fraction x, liquid heating, then evaporation at T_b = 3560 K only. One step cannot heat or cool the
    particle past the local gas temperature (overshoot limiter).
  * **Walls:** model `"state"`. A particle with any liquid deposits on contact. A solid particle rebounds with
    normal restitution 0.8 and tangential coefficient 1.0. The axis is a symmetry line.
  * **Time step:** 5 × 10⁻⁵ s (checked against 1.25 × 10⁻⁵ s; section 4.3.3).
* `ParticleParametricStudy` sweeps states × diameters × release radii and writes one CSV row per trajectory.
  The row holds the fate (`outlet`, `wall_hit`, `upstream_escape`, `fully_evaporated`, `max_steps`), the melt fraction, the mass
  loss, and the melting and residence times and positions.
* Release: z = 1 mm inside the injection probe, at the carrier mean velocity (1.84 m s⁻¹ per slpm), r_0 from
  0.1 to 1.5 mm (8 positions), d = 20-400 µm in 10 µm steps (`scripts/particles/run_particles.py`).

Classification used in the paper (`scripts/particles/analyse_particles.py`): a particle is **recovered** if it
leaves through the outlet fully molten with a mass loss of at most L = 10%. The **thermal envelope** marks
where at least F = 50% of the release positions melt fully with a mass loss of at most L. The **recovery
envelope** additionally requires the particles to reach the outlet. The analysis also reports the sensitivity
to L = 5/20% and F = 30/70%.

## Interactive solver (`main.py`)

`python main.py` opens a PySide6/pyqtgraph window that steps the solver and shows the fields live. It loads
`load_file_name` from `data/plasma_states/` (default `P05_Q1`) and saves to `save_file_name` (default
`P05_Q1_gui`). For unattended runs use `scripts/plasma/run_plasma.py`, which runs the same
`ICPSolver.iterate_once` loop with automatic power targeting and convergence checks.
