# Diffeomorphisms of arbitrary finite smoothness violating Shub's entropy conjecture

**Qian Peng and Peiwei Wu** · December 27, 2026

The [paper](main.pdf) fixes one closed connected oriented smooth manifold and one smooth reference diffeomorphism. For every integer r ≥ 1 it constructs an orientation-preserving representative Fᵣ isotopic to the reference through Cʳ diffeomorphisms. Both Fᵣ and its inverse are Cʳ. The representative varies with r. The dimension is 65 + 8b for a single finite integer b ≥ 24. The construction does not specify b = 24.

With λ = (3 + √5)/2, the topological entropy is exactly **7 log λ**. The logarithm of the homological spectral radius is **8 log λ**, already in degree 16. The rank-256 integral action there is the eighth tensor power of the matrix with rows (2, 1) and (1, 1). Each ergodic measure sees at least one fixed position. Seven independent positions realize the entropy lower bound.

## Reading the proof

- Sections 2–5 construct the two signed models and encode the motion of a predicted point with a fixed number of parameters.
- Sections 6–8 compare two unbounded delays, control the mixed derivatives of the prediction and compute entropy on each trapping block.
- Sections 9–10 put the forward and inverse blocks on the same smooth double and compute the integral homology action.
- Section 11 proves that the exponential derivative growth rate in each direction is cr for a constant c independent of r. Yomdin's theorem requires at least r log λ / 16 for any Cʳ representative in this class with entropy at most 7 log λ. The construction matches the linear order. The optimal constant and the finite-class entropy infimum remain open. The smooth minimum is 8 log λ and is attained.
- Section 12 gives exact integer and Hölder regularity by local conjugation. The convergence estimate alone does not decide whether the original Fᵣ is Cʳ⁺¹.

The introduction discusses [Gogolev's December 4 workshop abstract](https://dynsys.s3.us-east-1.amazonaws.com/DW-2026-schedule.pdf#page=2). The abstract mentions a possible invertible modification in dimension 60 without specifying its regularity separately or giving a proof. No priority claim is made.

## Reproduction

The [source](main.tex) includes the bibliography. To rebuild with Tectonic, run `tectonic main.tex`. With the TeX bundle cached, `tectonic -C main.tex` builds offline.

Run the [standalone checks](verify.py) with Python 3.10 or later, with assertions enabled.

```sh
python3 -I -B verify.py
```

The program uses only the standard library and needs no input files or network. A successful run ends with `PASS` and exits with status zero.

| Calculation | Finite checks |
| --- | --- |
| Integral action | Inverse products and characteristic polynomials from power traces for tensor powers 0 through 8, the full 256 × 256 inverse product, and the expected ranks |
| Branches | Signed and unsigned word enumeration through length 10, count recurrence through 2,048, and 50 alternating edges for both signs |
| Sampling and delays | All 5,832 triples of phase cells including endpoints, bilinear slacks, gain indexing and old-register bounds |
| Derivatives | Taylor and labelled-partition calculations through total order eight in scalar and bivariate models, sample smoothing scales, half-ratio tails and row exponents at selected orders through 1,000 |
| Inversion | Cutoff and derivative inequalities at sample parameters and 48 rational examples of recovering a base point for the register correction |

These arithmetic tests do not build the manifold, certify a uniform estimate over infinite histories, or compute topological entropy. The geometric, analytic and dynamical arguments are in the paper.

## Lean 4 Formalization Archive

`shub-finite-cr-lean4-v202.tar.gz` contains the verified Lean 4.35.0 core formalization of the finite-smoothness structural framework (36,827 declarations; zero `sorry`, zero custom axioms). The full analytic diffeomorphism construction remains in `main.tex`.
