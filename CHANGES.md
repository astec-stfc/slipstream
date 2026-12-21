# Changes

## Unreleased

- `Injector` tracks 2D `(r, z)` and 3D `(x, y, z)` HDF5 field maps, static magnetic or standing-wave RF, as the `file` of a `Cavity` or `Solenoid` (#39, #108).
- Field maps: 3D RF maps with complex (phasor) components and deflecting maps, as from CST for the CLARA TDC and racetrack gun; the on-axis check of `B` against `E` of 3D maps is now a least-squares fit of `curl B` on `E`, so a few percent of local solver error no longer refuses a map; `examples/xD_fieldmaps/gdf_to_hdf5.py` converts GPT 2D and 3D maps (#39, #109, #110).
- Fix `linac_twiss_table`: it ignored `tilt` and all multipole terms, so a vertical bend dispersed in `x` and an order-1 `MULT` was a drift; an element that couples `x` and `y` now raises (#102).
- Fix `periodic_twiss_table`, the optics of `NativeTracker(ibs=True)`: it ignored `tilt` and all multipole terms, so an order-1 `MULT` was a drift and a rolled quadrupole was upright; rerun IBS studies of such lattices. Beta stays uncoupled and the dispersion is now that of the coupled map: one-turn coupling above 0.05 raises, a smaller one (small roll errors) above 0.001 warns (#104, #113).
- Fix `periodic_twiss_table`: a plane with a one-turn phase advance above 180 degrees (fractional tune above 0.5) got a negative beta and the tune `1 - Q`; rerun IBS studies of such rings; an unstable plane now raises `ValueError` (#115, #113).
- Fix the elegant import of `RFDF` and `RFTM110`: `PHASE` was 90 degrees out (elegant's `PHASE=0` is the crest, native `phase_rad=0` the zero crossing); rerun imported deflecting-cavity studies, and drop any manual 90 degree correction (#103).
- Fix `parse_laura_lattice`: cavity wakes were applied once per structure instead of per cell (61 to 90 times too weak on CLARA), a deflecting cavity became an accelerating cavity (a powered one is now refused), and bend gradient, roll and fringe gap and quad roll were dropped; rerun LAURA-imported studies that use any of these. A wake switched off in LAURA is no longer applied. `Injector.from_laura` refuses a powered deflecting cavity too. Fix a `KeyError` in the LAURA importers for sections such as CLARA `S07` (#100, #101).
- `parse_laura_lattice` now marks CSR bends from LAURA's `simulation.csr_enable` (on by default), or from `csr_bends=[names]`; runs with `LinacTracker(csr=True)` now include CSR (#39, #101).
- Fix `apply_errors` and `resolve_rf_errors`: `PHASE`, `VOLT` and `FREQ` errors on a deflecting cavity (`tdc`) were dropped, and `NativeTracker(rf="lumped")` added them to the ring RF instead; a deflector jitter study now shows its effect and the ring cavity no longer takes it (#107, #111).

- Add `analysis.nonlinear.linear_map`: linearize a turn or a section once and reuse the 6x6 map for small-amplitude work; opt-in, existing results do not change (#46, #96).
- Fix `linear_optics`, `coupled_optics`, `chromaticity` and `closed_orbit` on a `double_single` ring: `create_graph=True` silently returned results with no gradient in the tensor strengths; it now raises `ValueError`, as `linear_map` does (#97, #112).

## 1.3.0

This release removes public names: `FlatChamber` and the modules `wakefields.multilayer.flat`, `.yokoya` and `.bessel`. Recompute stored `round_chamber_dipole_impedance` results for walls with dielectric or vacuum layers.

- Remove `FlatChamber` and the modules `wakefields.multilayer.flat`, `.yokoya` and `.bessel` with their functions. `Apertures` results do not change: the longitudinal factor it used was always one (#93).
- Rewrite `wakefields.multilayer.round` from the Mounet-Metral papers. This fixes `round_chamber_dipole_impedance`, which was wrong (or `nan`) for walls with dielectric or vacuum layers; recompute dipole results for such walls. For metal walls it was about 0.01 % off at `gamma` 1e5. Longitudinal results agree to 1e-6. Unusable inputs now raise `ValueError`, and the large-argument warning starts at 1e6 instead of 7e5 (#92, #93).
- Add `THIRD_PARTY_NOTICES` for the routines derived from elegant (#93).

## 1.2.2

Two fixes change results; rerun lumped ring runs with a fiducial or RF `PHASE` or `VOLT` errors, and runs with a bend `DX` error (or `DY` on a rolled bend), before reusing stored numbers.

- Fix the lumped ring RF kick (`NativeTracker(rf="lumped")`): `fiducial=` and RF `PHASE` and `VOLT` errors shifted the radiation-loss baseline with the phase, so a fiducial had almost no effect and a phase error was cancelled; the loss is now the design `U0`. Results of lumped runs with a fiducial or RF errors change (#86, #22).
- Fix the exit of a displaced bend: `DX` (and `DY` of a bend rolled by 90 degrees) left `x` off by `offset * angle^2 / 2` and the time of flight off by `offset * sin(angle)`; results with bend alignment errors change, in the Warp ring kernel too (#84, #85, #22).
- Test the Cartesian space-charge solver against the exact fields of uniform ellipsoids and Gaussian bunches, at aspect ratios up to 10:1 and `gamma` 1 and 3; with the default 32 nodes the Gaussian core field is 5 % low, second order in the cell size (#23, #88).

## 1.2.1

Wake tables built from an impedance change; rebuild any you saved and recheck numbers that came from them.

- Fix wake tables from impedances: the FFT window no longer wraps the low-frequency part around, which made the default grid badly wrong for a resistive wall; rebuild saved tables (#73, #79).
- Give the CUDA graph replay test of the linac LSC kick an absolute tolerance floor, so round-off no longer fails it (#81).

## 1.2.0

Several of these fixes change results; compare with 1.1.0 before reusing stored numbers.

- Refer each fiducialized cavity and TDC to the beam's arrival there, not at the end of the line; ring `rf="per_element"` no longer ignores `fiducial=`. Results that used `fiducial=` with several cavities change (#74, #75).
- Fix `TransverseWake.from_impedance`, which returned a time-mirrored wake for chamber-solver impedances; elegant `ZTRANSVERSE` tables now need `elegant_convention=True`; rebuild wake tables saved from the old result (#71, #72).
- Stop the Warp ring kernel and double-single from ignoring a deflecting cavity (#69, #70).
- Add the curved-frame field terms to bends with `K1` or higher; results off the mid-plane change and `NONLINEAR=0` elegant lattices now differ (#64, #68).
- Fix the path length of thick correctors; double-single now refuses corrector kicks (#65, #67).
- Keep the change of `tau` in float32 transport, torch and Warp; float32 results change (#59, #60, #62, #66).
- Use the free-space field for linac space charge without a pipe radius, and add `lsc_bins` and `lsc_smooth_passes` (#54, #58).
- Fix the sign of the linac longitudinal space-charge kick; earlier linac LSC results are wrong (#54, #57).
- Match the reference momentum ahead of the first element, as elegant does (#55, #56).
- Fix the RF energy balance in ramped tracking and add the booster ramp example (#50, #52).
- Fix quantum excitation with IBS in ramped ring tracking, which used the IBS-modified damping time.
- Fix `linac_twiss_table` beta, alpha and dispersion across RF sections.
- Add the CLARA GPSR examples (#16).
