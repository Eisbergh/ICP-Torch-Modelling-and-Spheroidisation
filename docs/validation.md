# Validation and verification

All numbers on this page are produced by the scripts named in each section. Section and figure numbers refer
to the revised paper.

## 1. Coupled 5 kW solution vs published PL-50 models (section 4.1, Fig. 3, Table 3)

`scripts/validation/centreline_validation.py` compares the centreline temperature and axial velocity of
`P05_Q1` with three published solutions for the same torch and operating point:

* Xue et al. (2001), FLUENT, extended-field (EF) and standard (ST) EM models;
* Bernardi et al. (2003a), FLUENT;
* Busse et al. (2021), OpenFOAM.

| Solution | Stagnation (mm) | Min u_z (m s⁻¹) at z (mm) | Return to u_z > 0 (mm) | Max u_z (m s⁻¹) at z (mm) | u_z at outlet | RMS diff. (m s⁻¹) |
|---|--:|--:|--:|--:|--:|--:|
| Present | 61.6 | −4.8 at 65.2 | 84.8 | 16.8 at 154.5 | 14.9 | – |
| Busse et al. | 61.4 | −4.1 at 65.6 | 85.0 | 17.2 at 152.2 | 15.4 | 0.49 |
| Bernardi et al. | 55.1 | −5.7 at 60.2 | 82.3 | 16.9 at 151.3 | 14.5 | 1.33 |
| Xue et al., ST | 60.3 | −7.2 at 65.5 | 90.2 | 17.5 at 138.8 | 14.8 | 1.80 |
| Xue et al., EF | 50.8 | −7.2 at 57.3 | 84.4 | 16.2 at 145.8 | 13.6 | 2.04 |
| Submitted code | 67.0 | −1.8 at 68.8 | 81.2 | 14.1 at 143.8 | 10.0 | 3.13 (3.31 vs Busse) |

How the table is built:

* The RMS difference is taken on 1000 uniform points over 55-200 mm, or up to the end of the published curve.
* Stagnation and return points are the first samples past the probe tip (z > 50 mm) with u_z < 0 and with
  u_z ≥ 0, respectively.

Beyond the ignition front (z > 65 mm), the centreline temperature differs by 61 K RMS from Busse et al. and
by 16 K RMS from Bernardi et al.

## 2. Electromagnetic field vs Bernardi et al. (2003a) (appendix A, Figs A1-A2, Table A1)

`scripts/validation/em_benchmarks.py` compares E_θ and H_z of `P05_Q1` with the standard-approach curves of
Bernardi et al. (figures 7-14, panel a). The comparison lines are z = 102 mm (radial) and r = 25 mm (axial).
The curves were extracted exactly from the vector graphics of the PDF (see `data/validation/README.md`).

The metric is the mean (and maximum) absolute difference over the common range, as a percentage of the range
of the published profile.

| Quantity | Line | Mean (%) | Max (%) |
|---|---|--:|--:|
| Re E_θ | z = 102 mm | 4.5 | 8.2 |
| Im E_θ | z = 102 mm | 4.6 | 8.4 |
| Re E_θ | r = 25 mm | 0.6 | 1.8 |
| Im E_θ | r = 25 mm | 0.9 | 2.4 |
| Re H_z | z = 102 mm | 2.9 | 6.7 |
| Im H_z | z = 102 mm | 4.9 | 15.7 |
| Re H_z | r = 25 mm | 1.3 | 3.1 |
| Im H_z | r = 25 mm | 1.9 | 6.2 |

On the radial line the present profiles are displaced towards the axis by 0.6-0.9 mm. Shifted by this
amount, the mean deviations drop to 0.7-1.1% (columns `best_radial_shift_mm` and `mean_dev_pct_after_shift`
of `outputs/validation/em_bernardi_deviation.csv`). Both results are coupled solutions, so the comparison
includes the differences between the two computed temperature fields and is not a test of the field solver
alone.

**History.** The submitted manuscript reported deviations of 1.28-4.15% from a comparison in which the
temperature field of Bernardi et al. was imposed. The script and input data for that comparison were not
preserved, so it could not be reproduced. The comparison above replaces it in the revision.

## 3. Analytic EM tests (appendix A, Fig. A3)

**Skin depth** (after Busse et al. 2021, figure 4). Setup:

* uniform σ = 2500 S m⁻¹ throughout the domain, 3 MHz, analytic skin depth δ = 5.81 mm;
* |H| along the radial line through the middle coil turn, normalised by its wall value, compared with
  exp(−x/δ).

The fixed-point iteration of the production solver diverges for this case, so the problem is solved with
`magnetic_vector_solver_direct`. With `BzBr_nonuniform` the largest difference inside δ is 2.1% and the
difference at x = δ is 2.2%. With the production `BzBr` the difference at x = δ is 4.1%. Busse et al. report
less than 3%.

**Coil in air** (`scripts/validation/validate_magnetic_field.py`, after Busse et al. 2021, figure 3). With
σ = 0, the on-axis H_z is compared with the analytic Biot-Savart field of the three loops. With
`BzBr_nonuniform` the peak differs by about 5%. This is not used in the paper. The remaining difference comes
from A_θ in the first cells next to the axis; see [known_limitations.md](known_limitations.md).

## 4. Mesh independence (appendix B, Table B1, Fig. B2)

Four grids at 5 kW, coil current fixed at 151 A (`scripts/mesh/mesh_study_analysis.py`):

| Grid | Cells | P (kW) | T_max (K) | U_max (m s⁻¹) | Min centreline u_z | Stagnation (mm) |
|---|---|--:|--:|--:|--:|--:|
| Coarse | 3432 (88 × 39) | 4.99 | 9907 | 16.74 | −4.87 | 61.4 |
| Production | 6552 (126 × 52) | 4.98 | 9912 | 16.84 | −4.78 | 61.6 |
| Fine | 13 528 (178 × 76) | 4.98 | 9914 | 16.90 | −4.61 | 62.0 |
| Finest | 27 324 (253 × 108) | 4.95-4.98 | 9914-9916 | 16.92-17.09 | −4.71 | 62.0 |

## 5. Convergence (appendix B)

For the 5 kW reference solution, over the final window of 2000 steps (`data/plasma_states/P05_Q1.json`):

* largest relative field update 2.8 × 10⁻⁷;
* absolute mass residual 6 × 10⁻¹⁰;
* relative changes of P, T_max and U_max: 3 × 10⁻⁵, 7 × 10⁻⁷ and 1.5 × 10⁻⁴.

The 2-3 slpm cases settle into a weak limit cycle. Their integral quantities are steady to within 0.5%.

## 6. Particle model checks (section 4.3.3)

`scripts/particles/particle_checks.py`:

* **Time step** 5 × 10⁻⁵ s vs 1.25 × 10⁻⁵ s: 89 of 90 trajectories end with the same fate (the other one
  changes between two loss modes); mass loss differs by at most 0.33 percentage points.
* **Biot number** at most 0.0052, so the particles are thermally thin.
* **Capillary relaxation:** 98.8% of the recovered particles have time to become spherical.
