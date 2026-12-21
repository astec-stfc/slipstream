# Plans

The direction of the project, kept short. It is not a work log: details and discussion live in the linked issues, and finished changes are listed in
[CHANGES.md](CHANGES.md). Tick an item when the merge that completes it lands.

Work is taken in this order: wrong results, then validation of physics that already exists, then performance, then new capability. Items labelled
[`deferred`](https://github.com/astec-stfc/slipstream/issues?q=is%3Aissue+is%3Aopen+label%3Adeferred) are not listed here: they wait for a concrete
use case.

## Wrong results

- [x] Transverse wake from a chamber-solver impedance was time-mirrored (#71)
- [x] Fiducialized cavities were all referred to the end-of-line arrival time (#74)
- [x] Wake tables from an impedance wrapped the low-frequency part around the FFT window (#73, #79)
- [x] A displaced bend left at the wrong position and time of flight (#84, #85)
- [x] The lumped ring RF kick followed a fiducial or RF error with its loss baseline (#86, #87)
- [x] LAURA import under-applied cavity wakes, accelerated in deflecting cavities and dropped magnet fields (#100)
- [x] The linac Twiss table ignored element tilt and multipole terms (#102)
- [x] The ring Twiss table ignored element tilt and multipole terms (#104)
- [x] Elegant `RFDF`/`RFTM110` import was 90 degrees out of phase (#103)

## Validation of existing physics

- [x] Transverse wakes, alignment errors and fiducialisation against elegant, with permanent gates in the validation repository (#22, #84, #86)
- [x] Space charge: non-axisymmetric and flat beams against exact ellipsoid and Gaussian fields (#23, #88)
- [ ] Space charge: a flat beam against ASTRA, and a drift reference that is not PIC (#23)
- [ ] Injector IBS against an external reference, with real-machine convergence (#24)
- [ ] Every Slipstream change tested automatically from the validation repository
      ([slipstream-validation#14](https://github.com/astec-stfc/slipstream-validation/issues/14))
- [ ] ASTRA comparisons back in the nightly ([slipstream-validation#18](https://github.com/astec-stfc/slipstream-validation/issues/18))

## Performance and gradients

- [ ] Graph-capturable, gradient-safe collective effects, including the retarded CSR drift and Warp kernels (#2, #42)
- [ ] Warp whole-turn ring kernel: real-lattice parity and cold-start cost (#40)
- [ ] CSR kernel: promote or retire the sub-quadratic candidate (#41)
- [x] Reuse a linear map for linear workloads (#46)
- [ ] Differentiable injector follow-ons (#44)

## Physics reach

- [ ] CSR history from the upstream bend, and finite-gap shielding (#21)
- [ ] Bend radiation beyond aligned pure dipoles, and in the ring (#26)
- [ ] Injector wakes: dipole tables, gradients, CUDA float64 (#29)

## Use and interfaces

- [ ] Lattice import: expressions, repeats and includes, and a MAD-X decision (#32)
- [x] 2D and 3D field maps in the injector (#39)
- [ ] LAURA interface follow-ons (#39)
- [ ] Generic linac matching (#25)
- [ ] Run provenance and scan-series grouping (#36)
- [ ] Analysis reports and plots (#34)
- [ ] Document the ASTRA momentum convention and tested low-charge settings (#19)
