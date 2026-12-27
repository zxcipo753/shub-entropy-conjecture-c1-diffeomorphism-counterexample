#!/usr/bin/env python3
"""Offline exact checks for main.pdf. Python 3.10+, standard library only.

These are finite arithmetic tests. They do not prove the smooth realization,
the infinite estimates or the entropy theorem. No files or network are used.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb, factorial
import sys

if not __debug__:
    raise SystemExit("Assertions must be enabled. Run python3 -I -B verify.py.")

A = ((2, 1), (1, 1))
B = ((1, -1), (-1, 2))
Id = ((1, 0), (0, 1))


def mul(X, Y):
    return tuple(tuple(sum(a*b for a, b in zip(row, col)) for col in zip(*Y))
                 for row in X)


def tensor(X, Y):
    return tuple(tuple(a*b for a in row for b in line)
                 for row in X for line in Y)


def homology():
    assert mul(A, B) == mul(B, A) == Id
    assert mul(A, A) == ((5, 3), (3, 2))
    assert mul(B, B) == ((2, -3), (-3, 5))
    # In the integer basis 1, lambda, with lambda^2=3 lambda-1.
    p, q = 1, 0
    for _ in range(8):
        p, q = -q, p+3*q
    assert (p, q, 2*p+3*q) == (-377, 987, 2207)
    half = [1, 1]
    T = I = ((1,),)
    for j in range(9):
        assert len(T) == len(I) == 2**j
        assert sum(T[i][i] for i in range(2**j)) == 3**j
        assert sum(I[i][i] for i in range(2**j)) == 3**j
        assert sum(comb(j, k) for k in range(j+1)) == 2**j
        # Compare the predicted multiplicities by traces of powers.
        for n in range(1, 12):
            tr = [2, 3]
            for _ in range(max(1, n*j, n)):
                tr.append(3*tr[-1]-tr[-2])
            twice_trace = sum(comb(j, k)*tr[abs(j-2*k)*n] for k in range(j+1))
            assert twice_trace == 2*tr[n]**j
        if j != 8:
            T, I = tensor(T, A), tensor(I, B)
            half = [x+2*y for x, y in zip(half+[0, 0], [0, 0]+half)]
    assert half[::2] == half[1::2] == [comb(8, j)*2**j for j in range(9)]
    assert half[16] == 256 and len(half) == 18 and 2*sum(half) == 26244
    assert 65+8*24-17 > 17
    # Check all entries in the actual degree-16 integer inverse product.
    assert mul(T, I) == tuple(tuple(int(i == j) for j in range(256))
                             for i in range(256))
    print("Integral action: full 256 x 256 inverse, ranks, reciprocal traces passed.")


def mul_poly(p, q):
    r = [0]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q):
            r[i+j] += a*b
    return r


def tensor_blocks():
    # Trace(A^k) for either choice of sign, by the characteristic equation.
    tr = [2,3]
    for _ in range(255):
        tr.append(3*tr[-1]-tr[-2])
    assert tr[8] == 2207
    # Form both integer blocks directly from the binary row/column labels.
    # Check their full matrix product via the middle digit of packed
    # dot products. All signed coefficients have magnitude <= 256^3.
    radix = 1 << 28
    for j in range(9):
        size = 1 << j
        left = []
        right = []
        diag, dual_diag = 0,0
        for u in range(size):
            a = b = 0
            for v in range(size):
                direct = 1 << (j - (u|v).bit_count())
                dual = (-1 if (u^v).bit_count()%2 else 1) << (u&v).bit_count()
                a = a*radix + direct
                b += dual << (28*v)
                if u==v:
                    diag += direct
                    dual_diag += dual
            left.append(a)
            right.append(b)
        assert diag == dual_diag == 3**j
        # Lower signed digits together have absolute value <1/2 ulp at
        # the coefficient of radix^(size-1), so nearest rounding is exact.
        assert 2*size**3 < radix-1
        shift = 28*(size-1)
        for u,l in enumerate(left):
            for v,r in enumerate(right):
                a = l*r
                if shift:
                    a = (a + (1 << (shift-1))) >> shift
                assert a % radix == int(u==v)
        # Recover the whole monic characteristic polynomial by Newton
        # identities using trace((A^tensor j)^k) = tr[k]^j.
        newton = [1]
        powers = [x**j for x in tr]
        for k in range(1,size+1):
            num = -sum(powers[k-i]*newton[i] for i in range(k))
            assert num % k == 0
            newton.append(num//k)
        # Independent factorization over Z into reciprocal pairs and 1s.
        factored = [1]
        for i in range(1+j//2):
            exponent = j-2*i
            factor = [1,-tr[exponent],1] if exponent else [1,-1]
            for _ in range(comb(j,i)):
                factored = mul_poly(factored, factor)
        assert newton == factored and abs(newton[-1]) == 1
    f = [0,1]
    for _ in range(16):
        f.append(f[-2]+f[-1])
    assert (f[16],f[14]) == (987,377) and 3*f[16]-2*f[14] == 2207
    assert 2207**2-5*987**2 == 4


def delay_slacks():
    """Check bilinear slacks by their four coefficients on the positive quadrant."""
    # In the first three rows use D=10+x, and in the last J=2000+x, a0=50+y.
    for f in (
        lambda x, y: 200*(10+x)*(y+1) - ((10+x)*(y+40)+100),
        lambda x, y: 200*(10+x)*(y+1) - ((11+x)*y+2*(10+x)+56),
        lambda x, y: 200*(10+x)*(y+1) - 100,
        lambda x, y: (4*(2000+x)+100)*(50+y)-16-(2000+x)*(67+y)-10,
    ):
        a = f(0, 0)
        b, c = f(1, 0)-a, f(0, 1)-a
        d = f(1, 1)-a-b-c
        assert min(a, b, c, d) >= 0
    assert 73-12 >= 50 and 87-73+1 <= 16
    assert 60-8 <= 55 and 120-83+1 <= 40 and 40+21+30 <= 100
    assert F(1, 4)*F(1, 64) < F(1, 128)
    print("Bilinear delay and contraction slacks have nonnegative coefficients.")


def branches():
    for P in (A, B):
        absolute = tuple(tuple(abs(x) for x in row) for row in P)
        edges = [[(i, j, 1 if P[j][i] > 0 else -1, a)
                  for j in range(2) for a in range(abs(P[j][i]))] for i in range(2)]
        paths = [(i, i, 1) for i in range(2)]
        signed = unsigned = Id
        x, y = 2, 5
        for n in range(2049):
            assert sum(map(sum, unsigned)) == x
            if n <= 10:
                counts, sums = [[0, 0], [0, 0]], [[0, 0], [0, 0]]
                for start, end, sign in paths:
                    counts[end][start] += 1
                    sums[end][start] += sign
                assert tuple(map(tuple, sums)) == signed
                assert tuple(map(tuple, counts)) == unsigned
                if n < 10:
                    paths = [(start, j, sign*s) for start, end, sign in paths
                             for _, j, s, _ in edges[end]]
            if n == 2:
                assert x == 13 and x**7 == 62748517
            signed, unsigned = mul(P, signed), mul(absolute, unsigned)
            x, y = y, 3*y-x
        # The numerical mu here is a transverse-coordinate test only.
        eps = 1 if P == A else -1
        z, w, mu = F(0), F(0), F(1, 64)
        for _ in range(50):
            z = F(1, 2)+eps*z/16
            w = F(1, 2)+eps*mu*w
            assert F(7, 16) < z < F(9, 16) and F(7, 16) < w < F(9, 16)
        for _ in range(50):
            z = eps*16*(z-F(1, 2))
        assert z == 0 and w != 0
    # For t=50+xi, the derivative upper bound prevents an early escape.
    for h in (1, 7, 50, 128, 1024):
        xi = F(1, 2**h)
        assert F(3, 2)**h * xi == F(3, 4)**h < 1
    print("Both signs: words through 10, counts through 2048, long-delay data passed.")


def phases():
    centers = (F(-1, 4), F(1, 4))
    plateau, radius = F(26, 100), F(40, 100)
    cuts = sorted({F(0)} | {(c+s*w) % 1 for c in centers
                            for w in (plateau, radius) for s in (-1, 1)})
    cells = cuts+[(a+b)/2 for a, b in zip(cuts, cuts[1:]+[F(1)])]
    assert len(cells) == 18
    choices = []
    for t in cells:
        hits = set()
        for i, c in enumerate(centers):
            offsets = [abs(t+j-c) for j in (-2, -1, 0, 1, 2)]
            assert sum(d <= radius for d in offsets) <= 1
            if min(offsets) <= plateau:
                hits.add(i)
        assert hits
        choices.append(hits)
    histogram = Counter()
    for triple in product(choices, repeat=3):
        winners = set(product(*triple))
        assert winners
        histogram[len(winners)] += 1
    assert histogram == {1: 1000, 2: 2400, 4: 1920, 8: 512}
    print("Plateau triples including endpoints:", dict(sorted(histogram.items())))


def delays():
    maximum = None
    for D in (10, 11, 20, 37, 100, 997):
        J = 200*D
        K = 4*J+100
        # Coefficientwise comparison of the affine inequalities in the delay comparison.
        assert D <= J and 40*D+100 <= J
        assert D+1 <= J and 2*D+56 <= J and 100 <= J
        for c in (50, 51, 145, 10000):
            for last in range(17):
                n = c+last
                m = J*(n+1)
                # u...p-1, gain on old contents at p, m-1 subsequent steps.
                old = -K*c+last+1+(m-1)
                assert old <= -(3*c-17)*J-100*c+16 <= -10
                assert (1-m)+(m-1) == 0
                maximum = old if maximum is None else max(maximum, old)
                assert F(1, 2**10)+F(1, 128) < F(1, 4)
        for m in (1, 2, 17, 101, 100000):
            n = J*(m+1)
            assert n+m+1 == (J+1)*(m+1)
    # Simulate additions after the preparation gain using rational arithmetic.
    for m in (1, 2, 65, 99, 321, 1024):
        L = 4
        stale = F(1, L**(m+11))
        goal = F(-1, 128)
        y = L*stale + F(1, L**(m-1))*goal
        for _ in range(m-1):
            assert abs(L*y) < F(1, 4)
            y *= L
        assert y-goal == F(1, L**11)
    assert maximum == -270984
    print("Delay and old-register exponents passed. Sample maximum:", maximum)


def partitions(indices):
    """Set partitions retaining labels, for the derivative composition formula."""
    if not indices:
        yield ()
        return
    i, rest = indices[0], indices[1:]
    for pi in partitions(rest):
        yield ((i,),)+pi
        for place in range(len(pi)):
            yield pi[:place]+((i,)+pi[place],)+pi[place+1:]


def polyprod(a, b):
    assert len(a) == len(b)
    return [sum(a[i]*b[j-i] for i in range(j+1)) for j in range(len(a))]


def jets():
    # Independent truncated-composition and labelled-partition computations.
    # The scalar g(x)=2x+x^2 has g^n(x)=(1+x)^(2^n)-1.
    # These are sample jets only, not derivatives of the geometric map.
    jmax = 8
    allparts = [tuple(partitions(tuple(range(j)))) for j in range(jmax+1)]
    assert [len(z) for z in allparts] == [1, 1, 2, 5, 15, 52, 203, 877, 4140]
    scales = [F(0), F(1)]
    for j in range(2, jmax+1):
        rhs = F(0)
        for pi in allparts[j]:
            assert sum(len(S) for S in pi) == j
            if len(pi) == 1:
                assert len(pi[0]) == j
                continue
            p = F(1)
            for S in pi:
                assert len(S) < j
                p *= scales[len(S)]
            if len(pi) == 2:
                rhs += 2*p
        scales.append(rhs/(2**j-2))
        assert scales[j] == 1
    cur = [0, 1]+[0]*(jmax-1)
    history = []
    for n in range(15):
        actual = [factorial(j)*cur[j] for j in range(jmax+1)]
        for j in range(1, jmax+1):
            assert actual[j] == factorial(j)*comb(2**n, j)
            assert actual[j] <= scales[j]*2**(j*n)
        history.append(cur)
        cur = [2*a+b for a, b in zip(cur, polyprod(cur, cur))]
    # Mixed two-variable coefficients of
    # 1/(1-C*(g^n(x)+g^m(y))) from independent geometric-series powers
    # and labelled set partitions. C models the reciprocal smoothing radius.
    for n, m in ((1, 1), (2, 5), (9, 2), (4, 7)):
        C = 3**(n+m+1)
        hx, hy = history[n], history[m]
        px, py = [[1]+[0]*jmax], [[1]+[0]*jmax]
        for i in range(jmax):
            px.append(polyprod(px[-1], hx))
            py.append(polyprod(py[-1], hy))
        for j in range(1, jmax+1):
            for a in range(j+1):
                b = j-a
                coef = sum(comb(p, i)*C**p*px[i][a]*py[p-i][b]
                           for p in range(1, j+1) for i in range(p+1))
                direct = factorial(a)*factorial(b)*coef
                parts = 0
                for pi in allparts[j]:
                    p = len(pi)
                    z = factorial(p)*C**p
                    for S in pi:
                        left = sum(k < a for k in S)
                        if 0 < left < len(S):
                            z = 0
                            break
                        h = hx if left else hy
                        z *= factorial(len(S))*h[len(S)]
                    parts += z
                assert direct == parts
                assert direct <= len(allparts[j])*factorial(j)*6**(j*(n+m+1))
    print("Composition and mixed jets: all bidegrees of total order 1..8 passed.")


def smoothing_and_series():
    for N in (1, 2, 9, 77):
        tau = F(1, 2048)
        radius = tau*F(1, 7**(N+1))
        assert radius*7**(N+1) == tau
        for j in (1, 2, 3, 4, 12, 40):
            assert radius**(-j) == tau**(-j)*7**(j*(N+1))
    # With ratio 1/2 the exact tail after row M is (2M+6)/2^M.
    for M in range(257):
        tail = F(2*M+6, 2**M)
        next_tail = F(2*M+8, 2**(M+1))
        assert tail-next_tail == F(M+2, 2**M)
        assert tail+sum(F(m+1, 2**(m-1)) for m in range(1, M+1)) == 6
    # Scalar model H=2, L_* = 4 H^(J+1). Compare exponents directly.
    for J in (1, 2000, 20000):
        for r in (1, 2, 3, 8, 20, 100, 1000):
            gain = r*(J+3)
            Q = r*(J+1)
            q = Q-gain
            assert q == -2*r and q < -1
            for m in (1, 2, 3, 80, 10001):
                nmax = J*(m+1)
                cost = (1-m)*gain + r*(nmax+m+1)
                assert cost == 2*Q+(m-1)*q
                assert (1-m)*Q + r*(nmax+m+1) == 2*Q
                for j in (0, 1, r-1, r):
                    assert (1-m)*gain + j*(nmax+m+1) <= cost
    # A first-order-sized gain need not control the second-order majorant.
    J = 2000
    assert (J+1)-(J+3) < 0 < 2*(J+1)-(J+3)
    print("Smoothing powers, row exponents through sample order 1000 and tails passed.")


def realization():
    # On the register output, the full straight segment is in the cutoff plateau.
    assert F(1, 2)+F(1, 128) < F(17, 32) < 1
    for L in (2, 5, 101, 10**12):
        assert F(1+256*L*L, L) <= 257*L <= L**10
    for b in (24, 25, 64, 500):
        assert 17 < 8+b and 9 < b+1
    # Algebraic model of the ordering G after pre-read and update, with S=id
    # in its linear range. Include a nontrivial affine base inverse and
    # test the pullback of the input after the zero-input step.
    checked = 0
    for n, k, t, x, v in product((2, 5), (-1, 0, 1), (F(-2, 3), F(3, 7)),
                                 (F(1, 5), F(-1, 3)), (F(1, 64), F(-1, 97))):
        read = x+k*v
        out_t = t+read/4+1
        out_x = n*read+out_t
        raw = n*v
        def pulse(t0, x0):
            return (t0*t0+x0*t0-x0**3)/1024
        updated = raw+pulse(t, read)
        recover = (out_x-out_t)/n
        clock = out_t-recover/4-1
        shifted = raw+pulse(clock, recover)
        assert abs(pulse(clock, recover)) < F(1, 128)
        assert shifted == updated and abs(raw) < F(1, 4)
        old = (updated-pulse(clock, recover))/n
        assert (clock, recover-k*old, old) == (t, x, v)
        checked += 1
    assert checked == 48
    print("Interior support, derivative budgets and", checked, "triangular models passed.")


def main():
    assert sys.version_info >= (3, 10)
    homology()
    tensor_blocks()
    print("Inverse products and characteristic polynomials through tensor power 8 passed.")
    delay_slacks()
    branches()
    phases()
    delays()
    jets()
    smoothing_and_series()
    realization()
    print("PASS. Finite tests only. See main.pdf for the analytic and topological proof.")


if __name__ == "__main__":
    main()
