# Scripts of the submitted version (kept for reference)

These scripts produced the results of the manuscript as originally submitted. They were run with the code
before the corrections described in `docs/code_corrections_2026.md` and they use the old folder names
(`saved_states/`, `particle_results/`, `journal_plots/`). They are not maintained and are not needed to
reproduce the revised paper.

| Script | Was used for | Replaced by |
|---|---|---|
| `mesh_study_submitted.py` | power and mesh tables and figures of the submitted paper | `scripts/mesh/mesh_study_analysis.py`, `scripts/plasma/summarise_plasma.py` |
| `run_particle_power_study_submitted.py` | particle power study (fixed injection velocity) | `scripts/particles/run_particles.py` |
| `validate_magnetic_field_submitted.py` | coil-in-air and skin-depth checks with the fixed-point EM iteration | `scripts/validation/validate_magnetic_field.py`, `scripts/validation/em_benchmarks.py` |

Their results are in `data/submitted_version/`.
