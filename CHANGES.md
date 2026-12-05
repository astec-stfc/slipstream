# Changes

## Unreleased

- Refer each fiducialized cavity and TDC to the beam's arrival there, not at the end of the line; ring `rf="per_element"` no longer ignores `fiducial=`. Results that used `fiducial=` with several cavities change (#74, #75).
- Fix `TransverseWake.from_impedance`, which returned a time-mirrored wake for chamber-solver impedances; elegant `ZTRANSVERSE` tables now need `elegant_convention=True`; rebuild wake tables saved from the old result (#71, #72).
