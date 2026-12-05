# Changes

## Unreleased

- Fix `TransverseWake.from_impedance`, which returned a time-mirrored wake for chamber-solver impedances; elegant `ZTRANSVERSE` tables now need `elegant_convention=True`; rebuild wake tables saved from the old result (#71, #72).
