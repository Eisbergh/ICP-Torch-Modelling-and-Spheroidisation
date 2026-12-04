# Published data used for validation

These curves were taken from the publications below. They are included only so that the comparisons in the
paper can be checked. The rights remain with the original authors and publishers. Please cite the original
papers if you use them.

## `centreline_5kW/`: centreline profiles of PL-50 torch models at 5 kW

| File | Source | Columns |
|---|---|---|
| `xue_fig14b_ST.csv`, `xue_fig14b_EF.csv` | Xue, Proulx and Boulos, J. Phys. D: Appl. Phys. 34, 1897 (2001), figure 14(b): centreline axial velocity, standard (ST) and extended-field (EF) models | `z_m`, `uz_m_s` |
| `bernardi_fig19a_T.csv`, `bernardi_fig19b_uz.csv` | Bernardi, Colombo, Ghedini and Mentrelli, Eur. Phys. J. D 27, 55 (2003), figure 19(a, b) | `z_m`, `value` (K or m s⁻¹) |
| `busse_fig8a_T.csv`, `busse_fig8b_uz.csv` | Busse et al., Computers & Fluids 216, 104807 (2021), figure 8(a, b) | `z_m`, `value` (K or m s⁻¹) |

**Method.** The figure pages were rendered at 400 dpi. Each curve was traced by its line colour, and the axes
were calibrated from the tick marks. This was done with one-off scripts that were not kept; the traced points
are the record. Expect a reading uncertainty of the order of the plotted line width.

## `bernardi2003a_em/`: E_θ and H_z of the standard approach (Bernardi et al. 2003a)

Source: Bernardi et al., Eur. Phys. J. D 27, 55-72 (2003). Figures 7-14, panel (a) (R_et = 12.5 cm), solid
lines (standard approach, ST).

| File | Quantity | Line |
|---|---|---|
| `bernardi2003a_fig7a_E_real_radial.csv`, `…fig8a_E_imag_radial.csv` | Re, Im E_θ (V m⁻¹) | z = 102 mm, columns `r_m`, `value_SI` |
| `…fig9a_Hz_real_radial.csv`, `…fig10a_Hz_imag_radial.csv` | Re, Im H_z (A m⁻¹) | z = 102 mm |
| `…fig11a_E_real_axial.csv`, `…fig12a_E_imag_axial.csv` | Re, Im E_θ (V m⁻¹) | r = 25 mm, columns `z_m`, `value_SI` |
| `…fig13a_Hz_real_axial.csv`, `…fig14a_Hz_imag_axial.csv` | Re, Im H_z (A m⁻¹) | r = 25 mm |

**Method.** No manual digitising was needed. The curves are the vector paths in the publisher PDF, with the
axes calibrated by a linear fit through the tick labels. They can be regenerated from your own copy of the
article:

```bash
python scripts/validation/extract_bernardi_em_profiles.py path/to/Bernardi2003_EPJD27_55.pdf
```
