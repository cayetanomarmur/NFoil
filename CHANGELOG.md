# Changelog

## 2.0.0 (December 2026)

New solver, models for wind-turbine airfoils, and a redesigned interface. **Results differ from the first release**, because several errors were corrected (see *Fixed*).

### Highlights

- Polars 14 to 59 times faster than the first release, 167 to 431 times faster than mfoil, and between as fast as XFOIL and 1.6 times faster, on the same computer.
- 468 of 468 cold starts converge on airfoils 12 to 50 % thick; 117 did before, and 455 do with XFOIL.
- Optional boundary-layer model for thick airfoils, closer to wind-tunnel data.
- Polars from −180° to 180°, with export to AeroDyn (OpenFAST).
- Results agree with XFOIL 6.99 when both use the same closures.

### Added

- `M.polar(alphas)`: polar in one call. Each point starts from the previous one; failed points are retried and, if necessary, skipped. An optional `callback` follows the progress and can stop it.
- `M.param.upgrade()`: model for sections 18 to 30 % thick, with RFOIL's equilibrium constants, a shear lag that depends on the shape factor, and a drag correction. Each part can be set separately (`GA`, `GB`, `klag`, `dragcorr`, `xctwake`, `lwgap`). The default model keeps its constants.
- `M.param.blmodel = 'xfoil'`: closures of XFOIL 6.99, to compare the codes on equal terms.
- `extend_polar` and `write_aerodyn`: extension of polars to ±180° (flat-plate or Viterna method), maximum drag estimated from the geometry, and AeroDyn files with the shape of the airfoil and the conditions of the calculation.
- Authorship and citation of NFoil at the top of every exported file.
- `environment.yml`: conda environment.
- `boundary_layer`, `velocity_profile` and `plot_profiles`: data of the boundary layer, and assumed turbulent velocity profiles drawn on the airfoil.
- Fully turbulent flow: `xftu = xftl = 0`.
- Coordinate files with a closed blunt trailing edge are detected and opened.
- `MODELS.md`: models, sources, validation and limits.
- `nfoil.pdf`: paper with the theory, the numerical method, the validation and two tutorials.

### Changed

- **Solver**
  - The transition location is an unknown of the Newton system. In the convergence tests, this gives the same result as eliminating it.
  - The boundary layer is swept station by station in every iteration, as in XFOIL, so that Newton only solves the coupling with the outer flow.
  - The linear system has one unknown per node instead of four.
  - Stagnation points on a panel node, and wakes behind thick bases, no longer prevent convergence.
  - Difficult points are approached from easier angles of attack (`M.param.autocont`).
  - Geometry-dependent matrices are computed once.
- The large kernels are compiled once instead of up to five times.
- The compiled kernels do not use `fastmath` or Numba threads, so several airfoils can be solved in parallel.
- A trip where the boundary layer is too thin to be turbulent acts further downstream, only as far as needed to obtain a solution (`M.param.Retrip`, `M.glob.retrip`).
- `cd` is divided by the chord, like the other coefficients.

### Fixed

- The effect of the airfoil on the wake velocity was missing.
- Turbulent stations started from laminar relations, and `cdf` and `cdp` used laminar friction everywhere.
- Forced transition was lost after the first iteration.
- Half of the influence of each wake panel on its end nodes was missing (also in mfoil).
- The influence on the airfoil of the wake sources between the trailing edge and the first half panel was incomplete (also in mfoil). Maximum lift changes by about 0.003, and the differences from XFOIL are smaller.
- The equation that closes sharp trailing edges had a wrong right-hand side (also in mfoil).
- `taichi_fields.py` needed mfoil to be installed.
- The flow-field maps used the vorticity of the inviscid solution, so they corresponded to a higher lift than the one computed. They now use the viscous solution.

### Interface

- New side panel: folding sections that show the current setting, with results and run buttons always in view.
- New controls for all the options above.
- Polars extrapolated from −180° to 180° with a button in *Aerodynamic Analysis*, which shows or hides them. They can be saved as a table or AeroDyn file.
- Progress bar and stop button, airfoil preview with thickness, and reference polars drawn over the results.
- Polars now take fixed transition into account; it was ignored.
- The first panel of *Boundary Layer Properties* always included the skin friction, whatever quantity was selected, and its legend was repeated.
- Invalid values are reported instead of ignored, and "start from the last solution" no longer mixes airfoils.
- Geist Serif font. The formulas of the plots have the look of LaTeX, which is no longer needed.

### Development

- This version was developed with Claude, by Anthropic. The first release was developed with Google Antigravity.

### Removed

- `ping()` and the internal residual functions of mfoil, replaced by the new kernels. Code that called them directly must be adapted.

## 1.0.0 (February 2026)

First release: mfoil with Numba kernels and dense matrices, about 18 times faster than the original on an M1 Max, with a graphical interface and flow fields on the GPU.
