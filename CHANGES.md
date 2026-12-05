# Changes

## Unreleased

- Fix `TransverseWake.from_impedance`, which returned a time-mirrored wake for chamber-solver impedances; elegant `ZTRANSVERSE` tables now need `elegant_convention=True` (#71, #72).
