# NFoil

**Numba-accelerated viscous airfoil analysis in Python, from thin sections to thick wind-turbine blades.**

NFoil solves the flow around subsonic airfoils with the same approach as XFOIL: a panel method coupled with an integral boundary layer. It is a fork of [mfoil](https://websites.umich.edu/~kfid/codes.html#mfoil), by Krzysztof J. Fidkowski, with its own solver, compiled with Numba, and a graphical interface. The name stands for *Numba Foil*.

- **Fast**: a polar of 16 angles with 200 panels takes about 0.2 s, some 290 to 350 times less than mfoil, and the same as XFOIL or less.
- **Robust**: 468 of 468 cold starts converge on 18 airfoils, from 12 to 50 % thick, including blunt trailing edges.
- **For wind turbines**: optional model for thick sections, polars from −180° to 180°, and export to AeroDyn (OpenFAST).

<img src="figs/gui_analysis.png" alt="NFoil interface: polar of the DU 97-W-300 airfoil" width="800"/>

## Documentation

| File | What it is about |
|---|---|
| [README.md](README.md) | Installation, short tutorial, interface, performance and accuracy |
| [MODELS.md](MODELS.md) | Models for thick and blunt airfoils, polars to ±180°, velocity profiles, comparison with XFOIL, solver, convergence tests and limits |
| [CHANGELOG.md](CHANGELOG.md) | What was added, changed and fixed in each version |
| [nfoil.pdf](nfoil.pdf) | Theory, numerical method, differences from XFOIL and mfoil, validation, and two complete tutorials |

## Install and run

```bash
git clone https://github.com/cayetanomarmur/NFoil.git
cd NFoil
conda env create -f environment.yml
conda activate nfoil
python gui.py
```

Without conda: `pip install numpy scipy matplotlib numba threadpoolctl customtkinter`, and `taichi` for the flow-field maps (optional).

The first run compiles the solver, which takes about 20 s. Later runs start in about 1 s.

## Tutorial

The DU 97-W-300, a wind-turbine airfoil 30 % thick, at its angle of maximum lift. Run it from the folder of NFoil.

**1. One operating point**

```python
import numpy as np
import matplotlib.pyplot as plt
import nfoil as nf

M = nf.nfoil(np.loadtxt('airfoils/DU-97-W-300.dat'), npanel=200)   # or nf.nfoil(naca='2412')
M.param.verb = 0                             # no messages
M.param.upgrade()                            # model for thick sections (optional)
M.setoper(alpha=12, Re=3e6, Ma=0.2)          # or cl=1.2 instead of alpha
M.solve()
print('converged:', M.glob.conv)             # a point is only valid if it has converged
print('cl = %.3f  cd = %.4f  cm = %.3f' % (M.post.cl, M.post.cd, M.post.cm))
```

```
converged: True
cl = 1.640  cd = 0.0283  cm = -0.112
```

**2. Boundary layer**

```python
B = nf.boundary_layer(M, 'upper')            # B.x, B.theta, B.dstar, B.Hk, B.cf...
print('separation at x/c = %.2f' % B.xsep)   # 0.83

fig, ax = plt.subplots(figsize=(8, 3.2), layout='constrained')
nf.plot_profiles(ax, M, 'upper')
ax.legend()
plt.show()
```

<img src="figs/velocity_profiles.png" alt="Boundary layer and velocity profiles on the DU 97-W-300 airfoil at 12 degrees" width="800"/>

The flow separates at 83 % of the chord, and is reversed near the wall behind that point. The thicknesses δ and δ* are computed. The velocity profiles are not: they are assumed, with the shape proposed by Swafford and the computed δ* and θ ([how](MODELS.md#velocity-profiles)).

**3. Polar, and all the angles**

```python
P = M.polar(np.arange(-20, 21))              # dict: alpha, conv, cl, cd, cm, xtu, xtl...
E = nf.extend_polar(P, M.foil.x)             # from -180 to 180 degrees
nf.write_aerodyn('DU97W300.dat', E, Re=3e6, name='DU 97-W-300')
```

**Other options**, to be set before solving:

```python
M.param.ncrit = 9                            # critical amplification factor
M.param.xftu, M.param.xftl = 0.05, 0.10      # fixed transition (x/c); 0: fully turbulent
M.param.blmodel = 'xfoil'                    # closures of XFOIL, to compare the codes
```

## Interface

`python gui.py` does all of the above without writing code:

- NACA generator or coordinate file, flap, and preview with thickness.
- Single points at an angle or at a lift coefficient, and polars with progress and stop. Reference polars can be drawn over the results.
- Free, fixed or fully turbulent transition, and choice of boundary-layer model.
- Export of all the results as text, and of polars to AeroDyn.

**Polars from −180° to 180°**, shown, hidden and saved with buttons:

<img src="figs/gui_polar_360.png" alt="Polar of the DU 97-W-300 airfoil from -180 to 180 degrees" width="800"/>

**Boundary-layer properties**, here at α = 12° and Re = 5·10⁶. Behind separation the skin friction is negative, and leaves the logarithmic scale:

<img src="figs/BL.png" alt="Boundary-layer properties of the DU 97-W-300 airfoil at 12 degrees" width="600"/>

**Flow-field maps** on the GPU, with [Taichi Lang](https://www.taichi-lang.org/), for the same case. The yellow line is the displacement thickness:

<img src="figs/gui_flow_field.png" alt="Velocity and pressure around the DU 97-W-300 airfoil at 12 degrees" width="800"/>

## Main Changes from Original `mfoil`

- **Speed.** The solver is compiled with Numba. The boundary-layer equations are eliminated station by station, which leaves a dense system with one unknown per node instead of a sparse one with four.
- **Convergence.** The boundary layer is marched in every iteration, as in XFOIL. The stagnation point is held on a node if it alternates between two panels, and points that fail are tried again from easier angles.
- **Corrections.** Two terms of the wake sources were incomplete, and the equation for sharp trailing edges is now that of XFOIL.
- **Thick airfoils.** Optional boundary-layer model based on published work on RFOIL, and treatment of blunt trailing edges.
- **Polars.** Computed in one call, extended to ±180°, and written for AeroDyn.
- **Tools.** Graphical interface, flow-field maps on the GPU, boundary-layer data and velocity profiles.

By default, the physical models are still those of mfoil. All the differences, also from XFOIL, are in section 3.7 of the [paper](nfoil.pdf).

## Performance

Time of a polar with 16 angles from 0° to 12° at Re = 10⁶, on a thin airfoil and on a wind-turbine airfoil:

<img src="figs/scalability_benchmark.png" alt="Time of a polar against the number of panels for mfoil, XFOIL and NFoil" width="800"/>

<!-- benchmark -->
| Airfoil | Panels | mfoil | XFOIL | NFoil | Speedup over mfoil | Speedup over XFOIL |
|---|---|---|---|---|---|---|
| NACA 2412 | 100 | 31.2 s (14/16) | 0.07 s | 0.07 s | 417x | 0.9x |
| NACA 2412 | 200 | 63.0 s (15/16) | 0.24 s | 0.22 s | 291x | 1.1x |
| NACA 2412 | 300 | 104.2 s (15/16) | 0.82 s (15/16) | 0.50 s | 207x | 1.6x |
| NACA 2412 | 400 | 156.4 s | 1.24 s | 0.94 s | 167x | 1.3x |
| DU 97-W-300 | 100 | 26.3 s (15/16) | 0.06 s | 0.06 s | 431x | 1.0x |
| DU 97-W-300 | 200 | 61.5 s (15/16) | 0.29 s (15/16) | 0.18 s | 348x | 1.6x |
| DU 97-W-300 | 300 | 103.5 s | 0.55 s | 0.39 s | 267x | 1.4x |
| DU 97-W-300 | 400 | 163.6 s | 1.12 s | 0.75 s | 217x | 1.5x |
<!-- end -->

(n/16): angles that converged, when not all did. Mac with Apple silicon, compilation not included. XFOIL is compiled in double precision with `-O3`; it converges to 1e-4, and NFoil to 1e-10. Where it is marked (15/16), it also spends its 50 iterations on the angle that does not converge. `mfoil.py` is used without changes, except for help with two lines while it runs: a typing error in the function that reads coordinates, and a comparison that stops recent versions of SciPy.

From a cold start, NFoil converges in **468** of 468 cases and XFOIL in 455 (18 airfoils, α = −8° to 16°, Re = 10⁶ and 10⁷).

## The model for thick airfoils, and RFOIL

XFOIL [1] tends to predict too much lift near stall, and too little drag, on the thick airfoils of wind turbines. RFOIL is a version of XFOIL modified for these airfoils by ECN (now part of TNO), NLR and TU Delft in 1996 [2, 4]. It keeps the panel method coupled with an integral boundary layer, and changes the turbulent boundary layer to improve the prediction of stall. It also includes the effect of blade rotation, and later versions corrected the drag [3, 4].

`M.param.upgrade()`, or *Upgraded* in the interface, takes the following from the published work on RFOIL:

- **Equilibrium constants.** They set the shear stress of a turbulent boundary layer in equilibrium with its pressure gradient. The values of RFOIL are used [3].
- **Shear lag.** The turbulent shear stress needs some distance to adapt to a change in the flow. XFOIL uses a constant rate, K = 5.6. In RFOIL, K falls to 3.65 as the flow separates, so that the shear stress recovers more slowly and stall comes earlier. The formula revised by TNO is used [4]: K = 4.625 − 0.975 tanh(0.8 Hk − 4.48), where Hk is the shape factor.
- **Drag correction.** The momentum thickness at the end of the wake is referred to the free-stream velocity before computing the drag [3].

| | XFOIL, and NFoil by default | RFOIL | NFoil with `upgrade()` |
|---|---|---|---|
| Equilibrium constants A, B | 6.7, 0.75 | 6.75, 0.83 | 6.75, 0.83 |
| Shear lag K | 5.6 | 5.6 to 3.65 | 5.6 to 3.65 |
| Equilibrium shear stress in the wake | x 1 | x 4 | x 1 |
| Turbulent velocity profiles | Swafford | Schlichting | Swafford |
| Drag correction, factor g | none | 0.18 | 0.45 |
| Blade rotation | no | yes | no |

**The upgraded model is not RFOIL**, and it has not been compared with it. The stronger shear stress in the wake is available (`M.param.xctwake = 4`) but not included, because it increased the maximum lift and, with the drag correction, gave too much drag in our tests. The model is optional, and the constants were not adjusted by us.

## Accuracy

- **Against XFOIL 6.99**, with the same closures, 56 points on five sections 12 to 35 % thick, α up to 12°: median differences of 0.0017 in cl and 0.3 drag counts, at most 0.008 and 2.1.
- **Against wind-tunnel data**, at Re = 3·10⁶ with a clean surface:

| Section | Quantity | Measured | Default model | `upgrade()` |
|---|---|---|---|---|
| DU 91-W2-250 | cl,max | 1.37 | 1.64 | 1.44 |
| | max L/D | 128 | 149 | 125 |
| DU 97-W-300 | cl,max | 1.54 – 1.57 | 1.77 | 1.66 |
| | max L/D | 98 | 127 | 105 |
| NACA 63₃-418 | cl,max | 1.30 – 1.39 | 1.71 | 1.49 |

- **Against CFD**, on the database of Papi et al. [5], sections 18 to 36 % thick at Re = 2.5 to 20·10⁶: the default model gives the same cl,max on average (± 8 %) and 10 % less drag (± 10 %) with free transition. This CFD gives a higher cl,max than the wind-tunnel data above, by 21 – 28 % on the same sections. 5200 of 5208 points converge.

**Limits.** Maximum lift is still overpredicted, more so with rough surfaces. `upgrade()` is not recommended above 36 % thickness. Beyond stall, the polar to ±180° is an empirical extrapolation. Vortex shedding and rotational effects are not modelled. Sources and details in [MODELS.md](MODELS.md).

## References

1. Drela, M.: XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils, in: Low Reynolds Number Aerodynamics, Springer, 1–12, 1989.
2. van Rooij, R. P. J. O. M.: Modification of the boundary layer calculation in RFOIL for improved airfoil stall prediction, Report IW-96087R, Delft University of Technology, 1996.
3. Ramanujam, G., Özdemir, H., and Hoeijmakers, H. W. M.: Improving Airfoil Drag Prediction, Journal of Aircraft, 53(6), 1844–1852, https://doi.org/10.2514/1.C033788, 2016.
4. Turrini, M., Koodly Ravishankara, A., Fritz, E., and Boorsma, K.: Slender Longer Aerodynamic Blade Enabler (SLABE) – Final Report, TNO 2025 R12861, https://publications.tno.nl/publication/34645553/eJ5MrsFW/TNO-2025-R12861.pdf, 2026.
5. Papi, F., Melani, P. F., and Bianchini, A.: An open database of high-fidelity, multi-Reynolds airfoil polars for wind turbine blade design, Wind Energ. Sci., 11, 1123–1145, https://doi.org/10.5194/wes-11-1123-2026, 2026. Data: https://doi.org/10.5281/zenodo.17639964

## Citation

If you use NFoil, please cite:

Martínez-Muriel, C. NFoil (2026), GitHub repository, https://github.com/cayetanomarmur/NFoil

## Development

NFoil is conceived and directed by Cayetano Martínez-Muriel, and its code has been written with AI assistants. Both have contributed to its development:

- **[Google Antigravity](https://antigravity.google/)** helped with the first release: the Numba version of mfoil, the first interface and the flow-field maps.
- **[Claude](https://claude.com/)**, by Anthropic, helps now: the present solver and interface, the models for thick airfoils, the validation and the documentation.

## License and acknowledgments

MIT License. Copyright (C) 2026 Cayetano Martínez-Muriel. The interface uses [Geist Serif](https://vercel.com/font?type=serif), included in `fonts/` under the SIL Open Font License; if your system does not load it, install `fonts/GeistSerif-Regular.ttf`. `airfoils/DU-97-W-300.dat` comes from the database of Papi et al. [5], under CC BY 4.0.

Many thanks to Krzysztof J. Fidkowski for [mfoil](https://websites.umich.edu/~kfid/codes.html#mfoil), and to Mark Drela and Harold Youngren for [XFOIL](https://web.mit.edu/drela/Public/web/xfoil/).

## Changelog

- **2.0.0** (December 2026): new solver, models for wind-turbine airfoils, polars to ±180° and redesigned interface. Results differ from the first release, because several errors were corrected.
- **1.0.0** (February 2026): first release.

Full list in [CHANGELOG.md](CHANGELOG.md).
