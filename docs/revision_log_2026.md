# Revision log, November-December 2026

What was done for the major revision of JPhysD-144558, in order. Use it with
[code_corrections_2026.md](code_corrections_2026.md) (what changed in the code) and
[reproducing_the_paper.md](reproducing_the_paper.md) (how to repeat each step).

## 1. Review of the referee reports

The editor's and referees' comments (E1-E3, R1, R2.1-R2.4d, R3.1-R3.6) were mapped to actions. The main
requests were:

* vector figures;
* a quantitative velocity validation;
* the physical meaning of the injection velocities;
* the dilute-loading and laminar assumptions;
* the radiation model and the wall-interaction coefficients;
* sensitivity of the processing thresholds;
* a shorter methods section;
* updated references.

## 2. Code audit (29 November)

Every module was read against the equations of the manuscript. Four errors affect the results:

* the argon thermal conductivity;
* a duplicated shear term;
* a mass leak at the tube tips;
* an unstable particle drag update.

Several mismatches between the code and the text were also found: wall temperatures, the release position of
the particles, the wall coefficients and the description of the mesh. See
[code_corrections_2026.md](code_corrections_2026.md).

## 3. Modelling decisions (29 November)

Agreed with the authors before any rerun:

* walls at 300 K at the surface;
* boundary-layer-mean conductivity with the Knudsen correction for particle heating;
* NIST-JANAF titanium properties;
* evaporation only at T_b;
* the "state" wall model (molten particles deposit; solid particles rebound with e_n = 0.8 and e_t = 1.0);
* the radiation correlation kept, with a ×0.5/×2 sensitivity;
* the injection-velocity study replaced by a carrier-gas-flow study at 1/2/3 slpm.

## 4. Plasma reruns (late November)

`scripts/plasma/run_plasma.py` was written to converge states without the GUI, with automatic power
targeting. The 22 cases in `data/plasma_states/` were run as resumable chains, starting from the submitted
states:

* 2-15 kW at 1 slpm;
* 2 and 3 slpm at 5 and 10 kW;
* radiation ×0.5 and ×2 at 5 and 15 kW.

Main changes with respect to the submitted code:

* U_max at 2 kW rose from 7.8 to 11.1 m s⁻¹;
* the 5 kW current fell from 161 to 151 A;
* an on-axis reverse flow appears downstream of the injection probe at 1 slpm.

## 5. Particle reruns (late November)

All particle studies were repeated with the corrected model: power, extension to 600 µm, carrier flow,
restitution 0.5, radiation, alternative snapshots and local-k sensitivity. Then the checks were run (time
step, Biot number, capillary relaxation) and the threshold sensitivity was computed. The main conclusion
changed: at 1 slpm, particles of about 40-230 µm (50-180 µm at 3 kW) melt but are thrown back by the reverse flow and deposit. The
carrier flow, not the power, controls recovery.

## 6. Mesh study (3 December)

The mesh study was repeated with the corrected code on four grids, at 151 A and 5 kW (table B1). For this,
`input.py` gained the `ICP_MESH` environment variable.

## 7. Validation against published solutions (3 December)

* **Centreline T and u_z.** Digitised from Xue et al. (2001, fig. 14b), Bernardi et al. (2003a, fig. 19) and
  Busse et al. (2021, fig. 8). The comparison gives table 3 and figure 3; the velocity RMS against Busse et al.
  is 0.49 m s⁻¹.
* **E_θ and H_z.** Extracted exactly from the vector PDF of Bernardi et al. (2003a, figs 7-14).
* **Skin-depth benchmark.** It had diverged with the fixed-point EM iteration. Adding
  `magnetic_vector_solver_direct` (direct solution with the Woodbury identity) made it stable; it now agrees
  with the analytic solution to within 2.2% inside the skin depth.
* **Coil-in-air test.** It showed a 45% error near the axis. The error was traced to the first-order radial
  derivative in `BzBr` on the stretched grid. `BzBr_nonuniform` reduces it to about 5%. The production runs
  were left unchanged because the effect on the Lorentz force is 0.7% (see
  [known_limitations.md](known_limitations.md)).

## 8. Manuscript and letters (3 December)

The revised manuscript was built from a Markdown source into the IOP Word template:

* sections 2-3 shortened;
* electromagnetic and numerical details moved to appendices A and B;
* new Introduction paragraphs and references;
* all figures regenerated as vector graphics.

The response letter opens with a section on the code corrections and then answers every comment. A cover
letter was also written.

## 9. Open-source release (3 December)

The code, data and figure scripts were collected into this repository:

* one script per figure and table;
* `make_all_figures.py`;
* all figures exported as PDF, SVG and PNG;
* data folders renamed;
* documentation.

Before release, every figure of the paper was regenerated from `data/` and checked against the manuscript
versions (pixel-identical where the data were unchanged). A short plasma run and a particle sample were
checked against the stored results.

## 10. Final checks (3 December)

**Torch schematic and tube geometry.** Figure 1 was redrawn to scale in two panels: (a) the whole torch and
(b) an enlarged view of the inlet. Every dimension of table 1 now has its own dimension line.

While redrawing it, we found that the plotting scripts drew the intermediate tube at r = 16.6-18.8 mm. The
solver and `input.py` use r = 18.8-21.0 mm. The error was in the solid-wall outline of the schematic, the
mesh figure and the `GEOM` mask in `Post_Process/plot_rev2.py`. The plasma and particle calculations were
never affected. All figures were regenerated, and only the drawn outlines and masks changed.

**References.** Every reference was checked against its PDF or its publisher record:

* Two citations of Boulos et al. (1994), Vol. 1, were replaced by Pfender and Lee (1985) and Lee, Chyou
  and Pfender (1985). Vol. 1 has no plasma-particle chapters.
* The statements attributed to Ding et al. (2019), Busse et al. (2021) and Bernardi et al. (2003a) were
  corrected.
* Missing DOIs, volumes and author lists were completed.

**Numbers audit.** An independent check compared 168 quantitative statements with the stored data. 27
mismatches were corrected, among them:

* the peak Joule heating, which is 1.4% from Xue et al., not 1.2%;
* the stagnation offsets, which are 6-30 mm;
* the size range of deposited particles, which is about 50-180 µm at 3 kW and 40-230 µm at 14-15 kW;
* the onset and extent of the confinement-tube eddy;
* the number of solid rebounds, which is 170;
* the relaxed convergence criteria of the 2 and 3 slpm cases, now stated in appendix B.

Two definitions differ in the scripts:

* `summarise_plasma.py` takes the stagnation point at the first *face* with u_z < 0, referenced to
  z = 49.5 mm. Table 3 takes the first *cell centre*, and the manuscript uses that definition.
* `wall_hit_z_mm` in the particle tables is the first wall contact. For the 50 trajectories that rebound
  and then deposit, this is not the deposit position.

## Final audit (4 December 2026)

An independent check-only audit of the revised manuscript against the stored data and the code found no
errors in the results. The text was tightened where it claimed more than the data show: the stagnation point
agrees with Busse et al. to within one axial cell (about 1 mm), not 0.2 mm; 40 µm particles deposit rather than
evaporate at 14-15 kW; the alternative snapshots of the 2-3 slpm solutions give identical outcome shares and
recovered windows, while 4 of 312 individual trajectories at 5 kW, 2 slpm change outcome. Figure 10 now has four
panels (baseline, mass-loss limit, position fraction and envelope size), and the wall distance in appendix A is
written d_w.

