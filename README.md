# A C¹ diffeomorphism violating Shub's entropy conjecture

**Qian Peng and Peiwei Wu** · December 27, 2026

The [paper](main.pdf) constructs an orientation-preserving C¹ diffeomorphism on a closed connected smooth manifold of dimension 65 + 8b for some finite integer b ≥ 24. With λ = (3 + √5)/2, the topological entropy is at most 7 log λ. The logarithm of the homological spectral radius is 8 log λ, already on the rank-256 integral group in degree 16 after extending scalars.

Eight copies of the matrix with rows (2, 1) and (1, 1) act by tensor product in degree 16. The clock forces at least one of the eight positions to be fixed on each ergodic component. Sections 5–7 explain how two waiting intervals permit an injective map to control a position even after arbitrarily long delays. Section 9 constructs the global inverse, and Section 10 computes the integral action.

## Files and reproduction

- [main.tex](main.tex) contains the proof and bibliography.
- [main.pdf](main.pdf) is the typeset paper.
- [verify.py](verify.py) runs finite checks using only the Python standard library.

Run the checks with Python 3.10 or later from this directory.

```sh
python3 -I -B verify.py
```

The script takes no inputs and requires no network access. It exits with status zero and prints a final `PASS` line when all assertions hold. To rebuild the paper with Tectonic and a locally cached TeX bundle, run `tectonic -C main.tex`.

## What the checks cover

| Calculation | Scope |
| --- | --- |
| Integral action | Tensor powers 0 through 8, inverse products, characteristic polynomials from power traces, eigenvectors over the quadratic field, and the ranks predicted by duality |
| Edge words | Signed enumeration through length 10, matrix bounds through 128, and the unsigned count through 2,048 |
| Sampling | All 5,832 triples of phase cells, including endpoints, and an exact 50-step example for each sign |
| Estimates | Coefficients of the delay and gain inequalities, selected series tails and exponents, scalar boundary jets, and triangular matrix examples |
| Numerical illustrations | Scalar waiting times, a radial profile, projected branches through six steps, and the disk homotopy |

The 257-dimensional shear matrices are test cases. The proof leaves the number of motion parameters unspecified and gives no example specifically in dimension 257. The simulations do not reconstruct an orbit on the closed manifold. The geometric construction, infinite-series estimates, global invertibility and entropy argument require the proofs in the paper.
