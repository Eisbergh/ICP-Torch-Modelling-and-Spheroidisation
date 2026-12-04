# Assumptions and known limitations

## Physical assumptions

These are stated in the paper, sections 2 and 4.5.

* Axisymmetric, steady, laminar flow (hot-jet Re = 48-192), no swirl, local thermodynamic equilibrium.
* No viscous dissipation or pressure work in the energy equation. No gravity in the gas.
* Coils represented as three axisymmetric current loops.
* Radiation: Miller and Ayen (1969) net-loss correlation, an optically thin fit that is zero below 9500 K.
  Its effect is bounded by ×0.5 and ×2 runs.
* Particles: one-way coupling, valid in the dilute limit (feed ≲ 1-2 g min⁻¹). Particles are spherical and
  thermally thin (Bi ≤ 0.005), evaporate only at the boiling point, and are not charged. The drag correlation
  has no property-variation or Knudsen correction (the heat transfer does).
* The carrier flow in slpm is converted to mass flow at 300 K. With standard conditions at 273 K the inlet
  mass flows would be about 9% higher. This was kept so that the inlet velocities match Busse et al. (2021).

## Numerical limitations

### H_z stencil near the axis (`ElectroMagnetic.BzBr`)

The production code computes B_z = (1/r) ∂(rA)/∂r with the central difference
((rA)_{j+1} − (rA)_{j−1}) / (r_{j+1} − r_{j−1}). On the strongly stretched radial grid this difference is
first-order. For a uniform axial field it overestimates B_z in the first cell off the axis by about 30%, and
the error falls off within about 2 mm of the axis.

`BzBr_nonuniform` uses three-point derivatives that are exact for quadratics, so it does not have this
error. The table compares the two for the 5 kW state:

| | `BzBr` (production) | `BzBr_nonuniform` |
|---|---|---|
| Change in the Lorentz force (L1 norm) | reference | 0.7% |
| Mean deviation of Re/Im H_z from Bernardi et al. at z = 102 mm | 2.9 / 5.0% | 2.9 / 4.9% |
| Skin-depth test, difference at x = δ | 4.1% | 2.2% |

The Lorentz force uses B_r from A and B_z only in F_r, and the effect is below 1%. The production runs were
therefore not repeated with the new stencil, so that they stay consistent with the results in the paper.
`BzBr_nonuniform` is used for all field diagnostics in `scripts/validation/`. The H_z arrays stored in the
`.npz` files come from the production stencil.

### Coil-in-air test

With σ = 0 the on-axis H_z differs from the Biot-Savart value by about 5% even with `BzBr_nonuniform`
(`scripts/validation/validate_magnetic_field.py`). The difference comes from A_θ in the first cells next to
the axis, where A ∝ r is resolved by very few points. The test is not part of the paper. The field in the
plasma region was checked against Bernardi et al. (appendix A).

### EM fixed-point iteration

The production update of the integral boundary condition (`magnetic_vector_solver`) is a fixed-point
iteration. It converges when cold, non-conducting gas separates the conducting plasma from the domain
boundary, which is true for every torch state. It diverges when the conductor reaches the boundary, as in the
uniform-σ skin-depth benchmark. Use `magnetic_vector_solver_direct` for such cases.

### Weakly unsteady cases

At 2 and 3 slpm the recirculation zone settles into a weak limit cycle in pseudo-time: ±4% in the
wall-eddy velocity, and below 0.5% in the integral quantities. These cases were accepted with looser
per-step criteria. Particle results computed from two different snapshots give identical outcome shares and recovered
windows; at 5 kW and 2 slpm, 4 of 312 trajectories change outcome and the mass loss differs by up to
2.4 percentage points (`data/particle_results/spread_*.csv`).

### Finest mesh

The 253 × 108 grid had not become stationary in the time available. Table B1 gives its range over the last
32 000 steps.

### Stored pressure

`p` in the `.npz` files is the last pressure-correction increment, not the modified pressure. Do not plot it.

### Poisson right-hand side

The right-hand side of the pressure equation scales ∂ρ/∂t by 0.8 (`poisson_alpha`). The term vanishes at
steady state, so it does not affect converged solutions.

## Open points

* **Argon thermal conductivity correlation.** The original literature source of the piecewise polynomial in
  `kf` has not been confirmed. The corrected implementation evaluates the polynomial as written; at low
  temperature it was checked against Chapman-Enskog theory.
* **EM comparison of the submitted manuscript.** The submitted version compared the field with Bernardi et al.
  using their imposed temperature field. The script and data for that comparison were not preserved. The
  revision replaces it with the coupled comparison in `scripts/validation/em_benchmarks.py`.
* **Digitised centreline profiles.** These were traced from page renders of the published figures. The
  one-off tracing scripts were not kept; the traced points are stored in `data/validation/centreline_5kW/`.
