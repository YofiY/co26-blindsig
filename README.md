# co26-blindsig

A Rust implementation, in progress, of the round-optimal lattice blind signature of Jeudy and
Sanders, "Tag-Friendly Lattice Sampler and Applications" (Asiacrypt 2026, ePrint 2026/083,
Appendix B), called CO26 below.

**Research prototype.** Not audited, not constant time, floating-point samplers. Do not use it
to protect anything.

The code is written from the paper. The authors' C implementation of the sampler and of the
standard-model signature (GPL-3) is used only as a reference to compare against in tests; none
of its code is copied here.

## Status

| Step | State |
| --- | --- |
| 1. Parameter sets (Tables C.1, C.4, C.5) | done |
| 2. Ring arithmetic | done |
| 3. Integer Gaussian sampler | done |
| 4. Gadget sampler | done |
| 5. Ring Gaussians with a covariance (SampleFz) | done |
| 6. Perturbation sampler and TSampler | done |
| 7. Standard-model signature |  |
| 8. Blind signature with a relation-check backend (no zero knowledge) |  |
| 9. The arguments π1 and π2 with LNP22, through [Jali](https://github.com/YofiY/jali) |  |
| 10. Benchmarks and per-step timers |  |

## Crates

- `crates/params`: the integer choices of each parameter set, and the widths and bounds derived
  from them with the formulas of Algorithms 4.1 and B.1. The tests compare them with the tables.
- `crates/ring`: integer polynomials modulo X^256 + 1, exact products through one NTT modulo a
  61-bit prime, reduction modulo q, conjugation, norms, inversion modulo a small prime; vectors
  and matrices over the ring.
- `crates/sampler`: a SHAKE256 randomness stream; discrete Gaussians over the integers with any
  centre and width (Karney's algorithm, in `f64`); the gadget sampler of Algorithm 3.2 (steps 3
  to 13); the fields ℝ[X]/(X^m + 1) in the Fourier domain and SampleFz, Gaussians over the ring
  with a covariance in the field; the perturbation sampler (Algorithm 3.3) and TSampler
  (Algorithm 3.2).

## Notes on the paper

- Table C.4 does not state its tailcut probability. Its four bounds B_{1,1}, B_{1,2}, B_2, B_3
  are reproduced to the printed digits with p = 2^-131 in Lemma 2.9 (Table C.1 uses 2^-20).

## Tests

```sh
cargo test --workspace
```
