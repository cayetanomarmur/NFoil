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
write_aerodyn('DU30.dat', E, Re=1e7, name='DU30')   # OpenFAST / AeroDyn airfoil file
```

The computed polar is kept up to 3° after stall (`margin`). The rest is **empirical, not computed**; `computed` tells which points are which. Compute enough angles to pass both stalls: `stall` is nan on a side without one.

| | `method='plate'` (default) | `method='viterna'` |
|---|---|---|
| Deep stall | Hoerner's plate normal force, scaled to Cd,max; reached at 30° | Viterna and Corrigan (1982) |
| Beyond ±90° | the same plate, and attached reversed flow near 180° | reflected with a factor 0.7, as in NREL's AirfoilPrep |
| Error in cl, 30 – 180° (rms) | 0.05 – 0.14 | 0.07 – 0.18 |
| Error in cd, 30 – 180° (rms) | 0.02 – 0.07 | 0.14 – 0.20 |

Errors are for NACA 0012 and 0021 at Re = 10⁶ against Sheldahl and Klimas (SAND80-2114), where the values for the 0021 are themselves partly synthesized. Cd,max comes from the coordinates (Timmer 2020, J. Phys. Conf. Ser. 1618, 052068) and is within 3 % of his measurements for the six sections checked. It is two-dimensional; for a finite blade give `cdmax`, e.g. Viterna's 1.11 + 0.018 AR. cm uses an assumed centre of pressure (mid-chord at 90°, 3/4 chord in reversed flow) and has not been compared with measurements. No unsteady (dynamic stall) parameters are written to the AeroDyn file.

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

Comparison with wind-tunnel data, clean, Re = 3·10⁶ (NFoil: Ncrit = 9, Ma = 0.2, 200 panels):

| Section | Quantity | Measured | Default | `upgrade()` |
|---|---|---|---|---|
| DU 91-W2-250 | cl,max | 1.37 | 1.64 | 1.44 |
| | max L/D | 128 | 149 | 125 |
| DU 97-W-300 | cl,max | 1.54 – 1.57 | 1.77 | 1.66 |
| | max L/D | 98 | 127 | 105 |
| | cd,min | 0.0103 – 0.0109 | 0.0091 | 0.0104 |
| DU 00-W2-401 | cl,max | 1.04 (α = 8.5°) | 1.29 (16.5°) | 1.02 (16.5°) |
| | cl at α = 8.5° | 1.04 | 0.98 | 0.78 |
| NACA 63₃-418 | cl,max | 1.30 – 1.39 | 1.71 | 1.49 |
| | cd,min | 0.0060 – 0.0062 | 0.0053 | 0.0060 |

The set was chosen among nine combinations by comparing with the three DU sections; NACA 63₃-418 was not used for that. The drag correction was calibrated by its authors on DU 97-W-300 and NACA 0012. Measured values: Timmer and van Rooij, J. Solar Energy Eng. 125, 2003; Bak et al. 2022 (DTU Poul la Cour tunnel); Ragheb and Selig 2011.

Comparison with the CFD database of Papi et al. [5] (URANS, 18 – 36 % sections, Re = 2.5 – 20·10⁶) at the same Re, Mach and Ncrit = 6. Mean difference NFoil − CFD, and standard deviation between cases:

| | Default, free | `upgrade()`, free | Default, turbulent | `upgrade()`, turbulent |
|---|---|---|---|---|
| cl,max | 0 ± 8 % | −11 ± 7 % | +2 ± 4 % | −13 ± 3 % |
| cd, −4° to 8° | −10 ± 10 % | +5 ± 11 % | −3 ± 9 % | +15 ± 12 % |
| max L/D | +20 ± 17 % | +1 ± 13 % | +9 ± 6 % | −7 ± 6 % |

The two references disagree: this CFD gives a cl,max 21 – 28 % above the wind-tunnel values of the table above. No value of this database was used to set the model. Of the 5208 points computed with the default model (−10° to 20°, free and turbulent), 5200 converge.

Limits:

- cl,max is still 5 – 15 % high on three of the four sections.
- **40 % sections: do not rely on `upgrade()`.** On DU 00-W2-401 the maximum agrees, but at the wrong angle, and the lift before stall is worse than with the default model.
- Rough blades remain poorly predicted. With transition fixed at 5 % on the upper surface, cl,max is 1.43 and 1.42 for the 25 and 30 % sections (1.16 and 1.17 measured), because the thickness added by the roughness is not modelled.
- The drag correction is meant for angles before stall and trailing edges thinner than 3 % of the chord. For flatbacks, set `M.param.dragcorr = 0`. It was calibrated with a wake of one chord, so keep `M.geom.wakelen = 1`. Its authors report about 10 % on thin airfoils and up to 30 % on thick ones; here, at α = 6° and Re = 3·10⁶, it is 10 % on NACA 0012, 18 % on DU 97-W-300, 44 % on DU 00-W2-401 and 46 % on NACA 4430. The last two are probably too much.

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
| 5208 polar points on the sections of the CFD database above, α = −10° to 20°, Re = 2.5 to 20·10⁶, free and fully turbulent | 5200 |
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
