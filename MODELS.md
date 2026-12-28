# NFoil: models, validation and limits

## Thick and blunt airfoils

- **Coordinates**: files that close a blunt trailing edge with points on the base are detected, and the contour is opened at the corners. Otherwise the base would be treated as a sharp trailing edge.
- **Flatbacks**: at high Re the equations may have no solution just behind a thick base, where Hk would drop below 1. There, Hk is held at its lower limit instead of solving the shape parameter equation; `M.glob.nlim` gives the number of wake stations affected (0 in normal cases).
- **Forced transition**: set `M.param.xftu`, `M.param.xftl` (x/c), e.g. 0.05 / 0.10 for rough blades, or 0 for a fully turbulent surface. A trip behind the stagnation point has no effect, as in XFOIL; the value 0 always acts.
- **Trips close to the stagnation point**: where the boundary layer is too thin to be turbulent, the equations have no solution. The trip acts from Re_theta = `M.param.Retrip` = 100 (200 if fully turbulent). If a point fails, 200 and 320 are tried automatically; `M.glob.retrip`, or `retrip` in the polar, is the value used.

By default, the physics is still that of XFOIL (see *Upgraded boundary-layer model* for a better model for thick sections): steady flow with an integral boundary layer. As with XFOIL, the maximum lift of thick sections tends to be overpredicted, vortex shedding from blunt bases is not modelled, and deep stall is only qualitative. There are no rotational corrections.

```python
import numpy as np
import nfoil as nf

M = nf.nfoil(np.loadtxt('DU30.dat'), npanel=200)
M.param.xftu, M.param.xftl = 0.05, 0.10     # leave out for free transition
M.setoper(alpha=0, Re=1e7)
P = M.polar(np.arange(-8, 17))              # dict: alpha, conv, cl, cd, cdf, cdp, cm, xtu, xtl, niter
```

## Polars from −180° to 180°

```python
from nfoil import extend_polar, write_aerodyn

P = M.polar(np.arange(-20, 21))
E = extend_polar(P, M.foil.x)                       # dict: alpha, cl, cd, cm, computed, stall, cdmax, join
write_aerodyn('DU30.dat', E, Re=1e7, name='DU30')   # OpenFAST / AeroDyn airfoil file, and DU30_coords.txt
```

The computed polar is kept up to 3° after stall (`margin`). The rest is **empirical, not computed**; `computed` tells which points are which. Compute enough angles to pass both stalls: `stall` is nan on a side without one.

| | `method='plate'` (default) | `method='viterna'` |
|---|---|---|
| Deep stall | Hoerner's plate normal force, scaled to Cd,max; reached at 30° | Viterna and Corrigan (1982) |
| Beyond ±90° | the same plate, and attached reversed flow near 180° | reflected with a factor 0.7, as in NREL's AirfoilPrep |
| Error in cl, 30 – 180° (rms) | 0.05 – 0.14 | 0.07 – 0.18 |
| Error in cd, 30 – 180° (rms) | 0.02 – 0.07 | 0.14 – 0.20 |

Errors are for NACA 0012 and 0021 at Re = 10⁶ against Sheldahl and Klimas (SAND80-2114), where the values for the 0021 are themselves partly synthesized. Cd,max comes from the coordinates (Timmer 2020, J. Phys. Conf. Ser. 1618, 052068) and is within 3 % of his measurements for the six sections checked. It is two-dimensional; for a finite blade give `cdmax`, e.g. Viterna's 1.11 + 0.018 AR. cm uses an assumed centre of pressure (mid-chord at 90°, 3/4 chord in reversed flow) and has not been compared with measurements. 

The AeroDyn file includes the shape of the airfoil from a second file, `<name>_coords.txt`, which must be in the same folder. With `shape=False` it is not written. The header has the conditions and options of the calculation, the range computed and the maximum drag. No unsteady (dynamic stall) parameters are written, because OpenFAST calculates them from the polar. Both files were read with OpenFAST 5.0.

## Upgraded boundary-layer model

```python
M.param.upgrade()      # before solving; the default model is not changed
```

This sets three published modifications of the XFOIL closures. None of the constants was fitted here:

| Option | XFOIL (default) | `upgrade()` | Source |
|---|---|---|---|
| Equilibrium locus `GA`, `GB` | 6.7, 0.75 | 6.75, 0.83 | RFOIL [3] |
| Shear lag `klag` | `'const'` (5.6) | `'rfoil2025'`: 4.625 − 0.975 tanh(0.8 Hk − 4.48) | RFOIL, revised by TNO [4] |
| Drag correction `dragcorr` | 0 (none) | `'auto'` (g = 0.45) | [3], eq. 25 |

Comparison with wind-tunnel data, clean, Re = 3·10⁶ (NFoil: Ncrit = 9, Ma = 0.2, 200 panels, slope fitted between −4° and 4°, angle of the first maximum of lift):

| Section | | Zero-lift angle | Lift slope (1/deg) | cl,max | Angle of cl,max | max L/D |
|---|---|---|---|---|---|---|
| DU 91-W2-250 | measured | −3.2° | 0.126 | 1.37 | 9.2° | 128 |
| | default | −3.5° | 0.134 | 1.66 | 15.0° | 148 |
| | `upgrade()` | −3.5° | 0.134 | 1.46 | 10.0° | 125 |
| DU 97-W-300 | measured | −2.2° | 0.128 | 1.54 – 1.57 | 12.5° | 98 |
| | default | −2.5° | 0.139 | 1.75 | 13.5° | 125 |
| | `upgrade()` | −2.4° | 0.140 | 1.65 | 11.5° | 103 |
| NACA 63₃-418 | measured | – | – | 1.30 – 1.39 | – | – |
| | default | −3.0° | 0.125 | 1.72 | 17.5° | 146 |
| | `upgrade()` | −3.0° | 0.125 | 1.51 | 16.0° | 126 |

Minimum drag: DU 97-W-300, measured 0.0103 – 0.0109, default 0.0091, `upgrade()` 0.0105; NACA 63₃-418, measured 0.0060 – 0.0062, default 0.0053, `upgrade()` 0.0060.

Measured values: zero-lift angle, slope, L/D and all those of DU 91-W2-250 from Timmer and van Rooij [7]; angle of maximum lift of DU 97-W-300 from Daniele [8]; cl,max and cd,min of DU 97-W-300 and NACA 63₃-418 from Bak et al. [9], as a range between wind tunnels.

- **Slope.** 6 to 10 % too high on the DU sections, with both models. In RFOIL and XFOIL it is attributed to the shape of the wake, taken from the inviscid solution [10], as here.
- **Stall.** The default model stalls too late, by almost 6° on DU 91-W2-250. `upgrade()` is within 1° on both DU sections.

The set was chosen among nine combinations by comparing with wind-tunnel data of DU sections; NACA 63₃-418 was not used for that. The drag correction was calibrated by its authors on DU 97-W-300 and NACA 0012, so the drag of DU 97-W-300 is not an independent check.

Coordinates: those of the database of Papi et al. [5], with one correction. Its file `DU-91-W2-250.txt` ends on the lower side at y = 0. The other published coordinates of this section are equal except near the trailing edge, and end at −0.0033 [6]. With the file as it is, the zero-lift angle is −2.6° and cl,max 1.54 (default) and 1.32 (`upgrade()`). With −0.0033 the angle is −3.5°, closer to the −3.2° measured, and this value is used in the tables.

Effect of each change, computed with NFoil with the same settings and coordinates:

| | cl,max DU 91-W2-250 | cl,max NACA 63₃-418 | cl,max DU 97-W-300 | max L/D DU 97-W-300 | cd,min DU 97-W-300 |
|---|---|---|---|---|---|
| Default | 1.66 (15°) | 1.72 (17.5°) | 1.75 (13.5°) | 125 | 0.0091 |
| Only `GA`, `GB` | 1.50 (13°) | 1.58 (16°) | 1.66 (12°) | 124 | 0.0090 |
| Only `klag = 'rfoil2025'` | 1.60 (12°) | 1.65 (17.5°) | 1.73 (13°) | 125 | 0.0091 |
| Only `dragcorr = 'auto'` | 1.66 (15°) | 1.72 (17.5°) | 1.75 (13.5°) | 104 | 0.0105 |
| `upgrade()` | 1.46 (10°) | 1.51 (16°) | 1.65 (11.5°) | 103 | 0.0105 |
| `upgrade()` with `klag = 'rfoil'` | 1.49 (12°) | 1.56 (15.5°) | 1.65 (12°) | 103 | 0.0105 |
| `upgrade()` with `xctwake = 4` | 1.51 (10.5°) | 1.60 (18°) | 1.69 (12°) | 84 | 0.0115 |

The physical meaning of each change is in section 4 of the [paper](nfoil.pdf).

Comparison with the CFD results published by Papi et al. [5] (unsteady RANS; no CFD was run for NFoil). NFoil was run on the 21 sections of the database, 18 – 36 % thick, with its coordinates, at the same Re (2.5 – 20·10⁶), Mach and Ncrit = 6. Mean difference NFoil − CFD, and standard deviation between cases:

| | Default, free | `upgrade()`, free | Default, turbulent | `upgrade()`, turbulent |
|---|---|---|---|---|
| Zero-lift angle | −0.1 ± 0.2° | −0.1 ± 0.2° | 0.0 ± 0.3° | 0.0 ± 0.4° |
| Lift slope | +5 ± 4 % | +5 ± 5 % | +6 ± 5 % | +4 ± 8 % |
| Angle of cl,max | +0.4 ± 2.2° | −2.3 ± 2.6° | +0.8 ± 1.7° | −1.9 ± 2.2° |
| cl,max | 0 ± 8 % | −11 ± 7 % | +2 ± 5 % | −12 ± 4 % |
| cd, −4° to 8° | −10 ± 10 % | +5 ± 11 % | −3 ± 8 % | +17 ± 14 % |
| max L/D | +20 ± 17 % | +1 ± 13 % | +10 ± 7 % | −7 ± 5 % |

The Reynolds number is that of the file names; the header of eight files gives another value. The largest differences are on FFA-W3-332, with a slope 18 – 21 % above the CFD, for a reason not found.

The two references disagree: on DU 97-W-300 and NACA 63₃-418 at Re = 2.5·10⁶, this CFD gives a cl,max 22 – 32 % above the wind-tunnel values of the table above. No value of this database was used to set the model. Of the 5580 points computed (−10° to 20°, free and turbulent), 5573 converge with the default model and 5576 with `upgrade()`.

Limits:

- The lift slope of the DU sections is 6 – 10 % high, with both models.
- cl,max is still 5 – 16 % high on the three sections compared with wind-tunnel data.
- `upgrade()` has not been compared with wind-tunnel data above 30 % thickness, or with the CFD above 36 %.
- Rough blades remain poorly predicted. With transition fixed at 5 % on the upper surface, cl,max is 1.44 and 1.42 for DU 91-W2-250 and DU 97-W-300 (1.16 and 1.17 measured [7]), because the thickness added by the roughness is not modelled.
- The drag correction is meant for angles before stall and trailing edges thinner than 3 % of the chord. For flatbacks, set `M.param.dragcorr = 0`. It was calibrated with a wake of one chord, so keep `M.geom.wakelen = 1`. Its authors report about 10 % on thin airfoils and up to 30 % on thick ones; here, at α = 6° and Re = 3·10⁶, it is 10 % on NACA 0012, 18 % on DU 97-W-300 and 46 % on NACA 4430. The last one is probably too much.

Other options: `klag = 'rfoil'` or `'qfoil'`, `xctwake = 4` (RFOIL's shear stress in the wake; in these cases it raised cl,max and, with the drag correction, overpredicted drag) and `lwgap` (length of the dead-air region behind a blunt base in base heights; 1 has been proposed, but it had little effect on the DU sections and reduced convergence with bases over 30 %).

## Velocity profiles

`boundary_layer(M, side)` gives the computed quantities of one side, from the leading to the trailing edge, and the point where the turbulent layer separates (`xsep`, or None). `plot_profiles(ax, M, side)` draws velocity profiles on the airfoil.

**The profiles are assumed, not computed.** The method only solves for integral quantities, so `velocity_profile` builds a turbulent profile from the three that define it at each station: H_k, Re_θ and c_f.

1. The shape is that of Swafford (AIAA J. 21, 1983), the sum of a wall part and an outer part:

   `u/ue = s uτ/(0.09 ue) atan(0.09 y⁺) + [1 − s π uτ/(0.18 ue)] tanh^½[(y/(a θ))^b]`

   with uτ = ue |cf/2|^½, y⁺ = y uτ/ν and s the sign of cf, which is negative in reversed flow.
2. The wall part follows from the computed cf. The factor of the outer part makes u = ue far from the wall.
3. The constants a and b are found numerically at each station, so that the integrals of the profile give the computed thicknesses: ∫(1 − u/ue) dy = H_k θ and ∫(u/ue)(1 − u/ue) dy = θ.
4. It is drawn from the wall to y = δ, normal to the surface, and only where the layer is turbulent.

The profile uses the computed cf and has the computed δ* and θ. Otherwise its shape is that of the assumed family, so it is an illustration.

## Comparison with XFOIL

`M.param.blmodel` selects the boundary-layer closures: `'nfoil'` (default, unchanged) or `'xfoil'`, which reproduces those of XFOIL 6.99 where they differ (amplification rate, laminar floor of the turbulent skin friction, midpoint skin friction, slope of the wake gap). Use `'xfoil'` when comparing the codes, so that the models are the same. The default closures are those of mfoil. All the differences between the three codes are in section 3.7 of the [paper](nfoil.pdf).

With the same closures, Re, Ncrit and panel nodes, on 56 points (five sections 12 to 35 % thick, α up to 12°, free and fixed transition), median differences are 0.0017 in cl and 0.3 counts in cd, and the largest are 0.008 and 2.1 counts. On flatbacks cd is up to 1.8 % lower.

A wider comparison, up to 16° and 50 % thickness, was made before the last correction of the wake sources and has not been repeated. There, single points near stall differed by up to 0.07 in cl and 40 counts, and one by 0.17 in cl.

## Solver

- **Transition location as an unknown.** `mfoil` and XFOIL eliminate it from the equations, which is singular when the amplification equation has a double root in the transition panel. Here it is an unknown of the Newton system, with n(x_t) = N_crit as its equation. In the convergence tests below, both ways converge in the same number of points.
- **Boundary-layer sweep in every iteration**, similar to XFOIL's `MRCHDU`: the boundary-layer equations are satisfied station by station, and only the viscous-inviscid coupling is left to Newton.
- **Structured elimination.** The three boundary-layer equations of each station are eliminated with local pivoting (which is safe at separation), leaving a dense system with one unknown per node instead of four.
- **Stagnation point.** It is not fixed: its position is recomputed in every iteration. Only if it alternates between two panels is it held on the node between them. Without this, 9 of the 468 cold starts below do not converge.
- **Reuse.** Everything that depends only on the geometry is computed once; polars start each point from the previous one and its derivative with respect to α. If a point fails, it is approached from easier angles (`M.param.autocont`).
- Allocation-free compiled kernels, without `fastmath` assumptions about NaNs and without Numba threads, so several airfoils can be run in parallel threads or processes.

## Convergence tests

| Set | Converged |
|---|---|
| 468 cold starts, 18 airfoils from 12 to 50 % thick, α = −8° to 16°, Re = 10⁶ and 10⁷ | 468 |
| 5580 polar points on the sections of the CFD database above, α = −10° to 20°, Re = 2.5 to 20·10⁶, free and fully turbulent, default model | 5573 |
| 1500 random NACA sections, 12 to 40 % thick, α = −18° to 22°, Re = 2·10⁵ to 2·10⁷, Ma ≤ 0.3 | 1475 |
| 585 extreme shapes, 40 to 80 % thick or with bases of 10 to 40 % of the chord | 533 |

XFOIL 6.99 converges in 455 of the first set from cold starts, and in 463 if they are computed as polars from 0° in steps of 1°. The effect of each change in the solver is in section 9 of the [paper](nfoil.pdf).

The hardest cases are thick sections at Re < 5·10⁵, deep negative stall, and bases of 30 % of the chord or more.

## References

1. Drela, M.: XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils, in: Low Reynolds Number Aerodynamics, Springer, 1–12, 1989.
2. van Rooij, R. P. J. O. M.: Modification of the boundary layer calculation in RFOIL for improved airfoil stall prediction, Report IW-96087R, Delft University of Technology, 1996.
3. Ramanujam, G., Özdemir, H., and Hoeijmakers, H. W. M.: Improving Airfoil Drag Prediction, Journal of Aircraft, 53(6), 1844–1852, https://doi.org/10.2514/1.C033788, 2016.
4. Turrini, M., Koodly Ravishankara, A., Fritz, E., and Boorsma, K.: Slender Longer Aerodynamic Blade Enabler (SLABE) – Final Report, TNO 2025 R12861, https://publications.tno.nl/publication/34645553/eJ5MrsFW/TNO-2025-R12861.pdf, 2026.
5. Papi, F., Melani, P. F., and Bianchini, A.: An open database of high-fidelity, multi-Reynolds airfoil polars for wind turbine blade design, Wind Energ. Sci., 11, 1123–1145, https://doi.org/10.5194/wes-11-1123-2026, 2026. Data: https://doi.org/10.5281/zenodo.17639964
6. Ashuri, T., and Zhang, J.: CompSim: Cross sectional modeling of geometrical complex and inhomogeneous slender structures, SoftwareX, 6, 155–160, https://doi.org/10.1016/j.softx.2017.04.003, 2017. Coordinates: https://github.com/ElsevierSoftwareX/SOFTX-D-16-00046
7. Timmer, W. A., and van Rooij, R. P. J. O. M.: Summary of the Delft University Wind Turbine Dedicated Airfoils, Journal of Solar Energy Engineering, 125(4), 488–496, https://doi.org/10.1115/1.1626129, 2003.
8. Daniele, E.: Numerical and experimental investigation of low Reynolds number wind turbine airfoils under stall and post-stall conditions, PhD thesis, Università degli Studi di Napoli Federico II, http://www.fedoa.unina.it/9232/, 2013.
9. Bak, C., et al.: Wind tunnel benchmark tests of airfoils, Journal of Physics: Conference Series, 2265(2), 022097, https://doi.org/10.1088/1742-6596/2265/2/022097, 2022.
10. Ramanujam, G., and Özdemir, H.: Improving Airfoil Lift Prediction, 35th Wind Energy Symposium, AIAA 2017-1999, https://doi.org/10.2514/6.2017-1999, 2017.
