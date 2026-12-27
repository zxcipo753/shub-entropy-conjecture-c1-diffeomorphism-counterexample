#!/usr/bin/env python3
"""Finite checks for the entropy example. Python 3.10+, standard library only.

The tensor, rank, word-count, phase, jet and exponent tests use exact
arithmetic. The scalar clock, cutoff mesh, ellipse and disk sweep examples
use floating point. The shears are examples of block inversion, independent
of any choices of charts or constants on the manifold.
"""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import atan2, comb, cos, exp, expm1, hypot, isqrt, log, pi, sin, sqrt

Q = Fraction


def eye(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def transpose(a):
    return tuple(zip(*a))


def matmul(a, b):
    cols = transpose(b)
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in cols)
                 for row in a)


def kron(a, b):
    return tuple(tuple(x * y for x in row for y in sub)
                 for row in a for sub in b)


def det2(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def absmat(a):
    return tuple(tuple(abs(x) for x in row) for row in a)


A = ((2, 1), (1, 1))
I = ((1, -1), (-1, 2))
V = ((0, 1), (1, 0))
LAM = (3 + sqrt(5)) / 2


# An exact quadratic number is a pair (a,b) meaning a+b*lambda.
def mul(z, w):
    a, b = z
    c, d = w
    return (a*c-b*d, a*d+b*c+3*b*d)


def lpower(k):
    ans = (1, 0)
    for _ in range(abs(k)):
        ans = mul(ans, (0, 1) if k >= 0 else (3, -1))
    return ans


def exact_positive(z):
    p, q = 2*z[0]+3*z[1], z[1]
    if q == 0:
        return p > 0
    if p >= 0:
        return q > 0 or p*p > 5*q*q
    return q > 0 and 5*q*q > p*p


def eigentest(t, x, eigen):
    for row, xi in zip(t, x):
        assert (sum(a*v[0] for a, v in zip(row, x)),
                sum(a*v[1] for a, v in zip(row, x))) == mul(eigen, xi)


def homology():
    assert matmul(A, I) == matmul(I, A) == eye(2)
    assert matmul(matmul(V, A), V) == absmat(I)
    assert det2(A) == det2(I) == 1
    assert mul(lpower(-1), lpower(1)) == (1, 0)
    assert exact_positive((-1, 1)) and exact_positive(lpower(-1))
    # Tensor all matrices, test exact eigenvectors and trace of each block.
    fw = bw = ((1,),)
    plus = [(1, 0)]
    minus = [(1, 0)]
    rank = 0
    blocks = 0
    for j in range(9):
        r = 2**j
        assert len(fw) == len(bw) == r
        assert transpose(bw) == bw
        eigentest(fw, plus, lpower(j))
        eigentest(bw, minus, lpower(j))
        spectrum = [(comb(j, k), lpower(j-2*k)) for k in range(j+1)]
        assert sum(m for m, _ in spectrum) == r
        trace = tuple(sum(m*v[t] for m, v in spectrum) for t in (0, 1))
        assert trace == (3**j, 0)
        assert sum(fw[i][i] for i in range(r)) == trace[0]
        assert sum(bw[i][i] for i in range(r)) == trace[0]
        # Integral inverse check using exact row recurrences for I tensor j:
        # right multiplication by I on one tensor slot at a time.
        for u, row in enumerate(fw):
            temp = list(row)
            for bit in range(j):
                for i in range(r):
                    if not (i & (1 << bit)):
                        h = i | (1 << bit)
                        x, y = temp[i], temp[h]
                        temp[i], temp[h] = x-y, 2*y-x
            assert temp[u] == 1 and sum(abs(x) for x in temp) == 1
            # Independent coordinate form for the constructed inverse.
            for v in range(r):
                factor = 1
                for b in range(j):
                    factor *= I[(u >> b) & 1][(v >> b) & 1]
                assert bw[u][v] == factor
        rank += 4*comb(8, j)*r
        blocks += 4*comb(8, j)
        if j != 8:
            fw, bw = kron(fw, A), kron(bw, transpose(I))
            plus = [mul(x, y) for x in plus for y in ((1, 0), (-2, 1))]
            minus = [mul(x, y) for x in minus for y in ((1, 0), (1, -1))]
    assert rank == 4*3**8 and blocks == 4*2**8
    assert lpower(8) == (-377, 987)
    assert 2*8+1 < (65+8*24)//2
    assert 17 < 8+24 and 9 < 24+1
    # Two copies of a hyperbolic toral automorphism.
    torus = ((2, 1, 0, 0), (1, 1, 0, 0), (0, 0, 2, 1), (0, 0, 1, 1))
    assert kron(eye(2), A) == torus
    assert max(i+j for i, j in product([1, -1], repeat=2)) == 2
    print("Integral block arithmetic: %d blocks, rank %d, rho = 987 lambda - 377." %
          (blocks, rank))


def path_counts():
    for P in (A, I):
        # Literal signed branches indexed by source.
        edges = ([(0, 1), (0, 1), (1, 1)], [(1, 1), (0, 1)]) if P == A else (
                 [(0, 1), (1, -1)], [(1, 1), (1, 1), (0, -1)])
        for j in range(2):
            for i in range(2):
                assert sum(s for v, s in edges[i] if v == j) == P[j][i]
        signed = unsigned = eye(2)
        words = [(i, i, 1) for i in range(2)]
        for n in range(1, 129):
            unsigned = matmul(absmat(P), unsigned)
            signed = matmul(P, signed)
            count = sum(map(sum, unsigned))
            assert count <= 2*3**n
            a, b = lpower(n)
            assert exact_positive((2*a-count, 2*b))
            assert exact_positive((2**7*lpower(7*n)[0]-count**7,
                                   2**7*lpower(7*n)[1]))
            if n <= 10:
                words = [(i, v, t*s) for i, u, t in words for v, s in edges[u]]
                assert len(words) == count
                for i, j in product(range(2), repeat=2):
                    assert sum(t for a0, b0, t in words
                               if (a0, b0) == (i, j)) == signed[j][i]
    assert 7*log(LAM) < 8*log(LAM)
    print("Graph covers: signed enumeration through 10 steps, powers through 128.")
    print("7 log(lambda) = %.12f, 8 log(lambda) = %.12f." %
          (7*log(LAM), 8*log(LAM)))


def protocol():
    # Exact interval coverage on all fractional phases, including seams.
    centers = (-Q(1, 4), Q(1, 4))
    outer, flat = Q(2, 5), Q(13, 50)
    assert 2*outer < 1
    assert centers[0]-flat <= -Q(1, 2) and centers[1]+flat >= Q(1, 2)
    assert centers[0]+flat >= centers[1]-flat
    for start, mid, end in ((8, 10, 12), (83, 85, 87), (165, 167, 169)):
        assert start < mid+centers[0]-outer < mid+centers[1]+outer < end
    # Enumerate all regions on which each plateau membership is constant.
    cut = sorted({Q(0), Q(1)} | {(v+w) % 1 for v in centers
                                 for w in (-outer, -flat, flat, outer)})
    phases = cut + [(u+v)/2 for u, v in zip(cut, cut[1:])]
    masks = set()
    for t in phases:
        hits = []
        for i, c in enumerate(centers):
            ds = [abs(t+k-c) for k in (-2, -1, 0, 1)]
            assert sum(d <= outer for d in ds) <= 1
            if min(ds) <= flat:
                hits.append(i)
        assert hits
        masks.add(tuple(hits))
    assert masks == {(0,), (1,), (0, 1)}
    channels = set(product(range(2), repeat=3))
    for a, b, c in product(masks, repeat=3):
        assert channels.intersection(product(a, b, c))
    assert Q(1, 4)*Q(1, 64) < Q(1, 128)
    assert 73-12 >= 50 and 87-73+1 <= 16
    assert 60-8 <= 55 and 120-83+1 <= 40
    assert 40+22+(169-140)+2 <= 100
    # The slacks for (6.4) are bilinear polynomials in nonnegative
    # D-10 and n (or m). Check all their coefficients by finite differences.
    def coefficients(p):
        c = p(0, 0)
        return (c, p(1, 0)-c, p(0, 1)-c, p(1, 1)-p(0, 1)-p(1, 0)+c)
    for slack in [
        lambda x,n: 200*(10+x)*(n+1) - ((10+x)*(n+40)+100),
        lambda x,m: 200*(10+x)*(m+1) - ((11+x)*m+2*(10+x)+56),
        lambda x,m: 200*(10+x)*(m+1) - 100,
        lambda x,y: (4*(2000+x)+100)*(50+y)-16-(2000+x)*(67+y)-10,
    ]:
        assert all(c >= 0 for c in coefficients(slack))
    # Uniform derivative majorant with q=H^(J+1)/L < 1/2:
    # sum_{m>=1}(m+1)q^(m-1) = (2-q)/(1-q)^2 <= 6.
    for q in [Q(1, 2), Q(1, 3), Q(1, 5), Q(1, 100)]:
        for n in (1, 17, 91):
            head = sum((m+1)*q**(m-1) for m in range(1, n+1))
            tail = q**n*((n+2)/(1-q) + q/(1-q)**2)
            assert head+tail == (2-q)/(1-q)**2 <= 6
    for m in (1, 2, 65, 99, 321, 1024):
        # Unscaled register experiment including the old term, exact.
        L = 4
        stale = Q(1, L**(m+11))
        goal = Q(-1, 32)
        y = L*stale + Q(1, L**(m-1))*goal
        for _ in range(m-1):
            assert abs(L*y) < Q(1, 4)
            y *= L
        assert y-goal == Q(1, L**11)
    print("Clock protocol: exact plateau partition, delay and gain slacks, series tails.")


def bump(t, center):
    u = (t-center)/10
    return 0.0 if abs(u) >= 1 else exp(-u*u/(1-u*u))


def wait_examples():
    # Scalar model after a passage has just slipped past the first zero.
    # Logarithms base 2 keep the contracted distance above underflow.
    # The first wait is exact for e1=0. The model uses one contracting
    # coordinate and then exact dilation, with other distance factors 1.
    trials = []
    for overshoot in (0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        t = 50 + overshoot
        clock = []
        ld = 0
        prep, read = None, None
        while t < 170:
            i = len(clock)
            if prep is None and t >= 84.5:
                prep = i
            if read is None and t >= 166.5:
                read = i
            clock.append(t)
            assert i < 40000
            d = 2.0**min(ld, 0)
            e2 = 1.0 if d >= 1 else 1-exp(-(d*d)/(1-d*d))
            inc = 1-bump(t, 50)-bump(t, 130)*(1-e2)
            assert 0 <= inc <= 1
            t += inc
            if t <= 112:
                ld -= 2
            elif 118 <= t <= 142:
                ld = min(0, ld+1)
        assert 84.5 <= clock[prep] < 85.5 and 166.5 <= clock[read] < 167.5
        n, m = prep+40, read-prep
        assert n <= 2000*(m+1) and m <= 2000*(n+1)
        assert m <= 10*(n+40)+100 and n <= 11*m+76
        trials.append((n, m))
    assert all(n < nn and m < mm for (n,m),(nn,mm) in zip(trials,trials[1:]))
    print("Two-wait scalar stress tests (n,m):", trials)


def derivative_checks():
    # Lower bound for e by its first three Taylor terms.
    assert Q(8, 10)/Q(5, 2) < Q(1, 2)
    assert Q(1, 16)+Q(22, 7*32) < Q(1, 4)
    assert Q(1, 2)+Q(1, 32) == Q(17, 32) < 1
    assert Q(1, 32)+Q(1, 2**10) < Q(1, 4)
    for L in (3, 9, 256, 2**500):
        sigma = Q(1, 1+256*L*L)
        for u in (Q(0), Q(1, 32), Q(1, 16), Q(L)):
            assert 0 < sigma <= 1/(1+256*u**2) <= 1
    for i in range(-999, 1000):
        u = i/1000
        slope = 0.2*abs(u)*exp(-u*u/(1-u*u))/(1-u*u)**2
        assert slope < 0.5
    assert Q(1, 4)*8 == 2 and all(Q(1, n)*2*n == 2 for n in (17, 256, 1024))
    assert Q(1,4)+Q(1,16) < Q(1,2) and 2*Q(1,16) < Q(1,2)
    assert Q(1,2)+Q(1,16) < 1
    for sign in (-1, 1):
        mu = Q(1, 64)
        mat = (sign*16,16,sign*mu,mu,mu,mu,mu,mu)
        det = 1
        for x in mat:
            det *= x
        assert det == 256*mu**6 > 0
    # Independent triangular block algebra. Row substitutions emulate
    # read, register, clock and base, including nonzero cross derivatives.
    for reverse in (-1, 1):
        jac = inv = eye(5)
        det = Q(1)
        for row, b, off in [
                (1,Q(2),{0:3,3:-4}), (2,Q(1,2),{0:-2,4:1}),
                (3,Q(1,128),{0:5,1:3,2:-1}), (4,Q(13),{0:9,1:2,2:-3}),
                (0,Q(1)+Q(reverse,2),{1:2,2:6}),
                (1,Q(1,4),{0:2}), (2,Q(1,64),{0:-2})]:
            s = [list(r) for r in eye(5)]
            t = [list(r) for r in eye(5)]
            s[row][row], t[row][row] = b, 1/b
            for col, value in off.items():
                s[row][col], t[row][col] = value, -value/b
            assert matmul(s,t) == eye(5)
            assert sum(map(abs,t[row])) <= 1+(1+sum(map(abs,off.values())))/b
            jac, inv, det = matmul(s,jac), matmul(inv,t), det*b
        assert det > 0 and matmul(inv,jac) == matmul(jac,inv) == eye(5)
    # Extension formula at the boundary for arbitrary first jets.
    assert 3-2 == 1 and -3+4 == 1
    # Scalar reflection in the normal argument. Test the constant,
    # tangential and normal terms of every affine monomial separately.
    for normal_degree in (0, 1):
        for tangent_degree in range(2-normal_degree):
            for z, r in product((Q(-2,3), Q(3,7)), (Q(-1,5), Q(-1,17))):
                def component(t):
                    return z**tangent_degree * t**normal_degree
                assert 3*component(-r)-2*component(-2*r) == component(r)
    print("Jacobian examples: bump, radial and gain bounds, signs, block inversion, boundary jets.")


def disk_checks():
    # Uniform slope avoidance slack with sigma=Delta/(100*9^N).
    for n in range(1, 60):
        assert 9**n * 12 * Q(1, 100*9**n) < 1
    # Exact squared chord test for the inverse branches on r >= a.
    for A0 in (Q(1, 8), Q(1, 6)):
        for s, t, cs in product(range(7), range(7), range(-5, 6)):
            r = A0+(1-A0)*Q(s,6)
            q = A0+(1-A0)*Q(t,6)
            x = A0+(r-A0)/7
            y = A0+(q-A0)/7
            assert (x-y)**2+2*x*y*(1-Q(cs,5)) <= (r-q)**2+2*r*q*(1-Q(cs,5))
    # Very thin ellipses, including orientation reversal.
    for axis in (1, 16, 2**18):
        for sign in (1, -1):
            for k in range(127):
                x, y = cos(k*0.13), sin(k*0.13)
                a = sign*axis*x + 0.01*y/axis
                b = y/axis + 0.01*x/axis
                r = hypot(a,b)
                assert a*sign*x+b*y > 0
                for s in (0.0, 0.25, 0.5, 0.75, 1.0):
                    d = hypot((1-s)*a/r+s*sign*x, (1-s)*b/r+s*y)
                    assert d >= sqrt(0.5)-1e-12
    # Radial clipping is taken modulo the boundary, represented by a pole.
    def disk(x, y):
        r = hypot(x,y)
        if r >= 1:
            return (0.,0.,-1.)
        if r == 0:
            return (0.,0.,1.)
        return (sin(pi*r)*x/r, sin(pi*r)*y/r, cos(pi*r))
    for i,j in product(range(-20,21), repeat=2):
        x, y = i/5, j/5
        c = max(-1,min(1,x))
        assert disk(x,y) == disk(c,y)
        assert disk(1,y) == (0.,0.,-1.)
        if x >= 1 or abs(y) >= 2:
            assert all(disk((1-s)*c+s,y) == (0.,0.,-1.)
                       for s in (0.,0.25,0.5,0.75,1.))
    print("Disk examples: strip count, chord bounds, directions and based sweep.")



def projected_paths():
    # An independent mesh for one allowed smooth central radius profile.
    # The symmetric smooth cutoff has integral 1/2 across the transition.
    # Only this numerical test uses trapezoidal quadrature and bisection.
    count = 4096
    def eta(u):
        if u <= 0:
            return 0.
        if u >= 1:
            return 1.
        v = exp(-1./u)
        return v/(v+exp(-1./(1-u)))
    values = [eta(i/count) for i in range(count+1)]
    integrals = [0.]
    for u,v in zip(values,values[1:]):
        integrals.append(integrals[-1]+(u+v)/(2*count))
    assert abs(integrals[-1]-.5) < 1e-12
    def c(r):
        t = 16*r-1
        if t <= 0:
            return r/4
        if t >= 1:
            return r/4+6*(r-3/32)
        i = int(t*count)
        frac = t*count-i
        return r/4+6/16*(integrals[i]+(integrals[i+1]-integrals[i])*frac)
    def inv(t):
        low, high = 0., .25
        for _ in range(54):
            m = (low+high)/2
            if c(m) < t:
                low = m
            else:
                high = m
        return (low+high)/2
    lo, hi = 1/16, .25
    for _ in range(55):
        m = (lo+hi)/2
        if c(m) < m:
            lo = m
        else:
            hi = m
    fixed = hi
    assert 1/16 < fixed < 1/4 and abs(c(fixed)-fixed) < 1e-13
    prev = 0.
    for k in range(2049):
        t = k/2048
        v = inv(t)
        assert abs(c(v)-t) < 1e-13
        if t >= fixed:
            assert v <= t+1e-13
            if prev >= fixed:
                assert v-prev <= 1/2048+1e-13
        prev = v

    # Branch maps on the quotient, including one reflected transition.
    # Rotate the noncentral charts to put centers on different rays.
    def back(edge,z):
        j, idx, sign = edge
        if idx == 0:
            return z*inv(abs(z))/abs(z) if z else 0j
        d = 0.5 if idx == 1 else -0.5
        return d+(z if sign == 1 else z.conjugate())*1j/16
    def forward(edge,z):
        j, idx, sign = edge
        if idx == 0:
            assert abs(z) <= .2500001
            return z*c(abs(z))/abs(z) if z else 0j
        d = 0.5 if idx == 1 else -0.5
        assert abs(z-d) <= 1/16+1e-7
        y = (z-d)*(-16j)
        return y if sign == 1 else y.conjugate()
    for P in (A,I):
        rows = []
        for i in range(2):
            row = [(i,0,1)]
            if P[i][i] == 2:
                row.append((i,1,1))
            row.append((1-i,len(row),P[1-i][i]))
            rows.append(row)
        for start in (0,1):
            branches = [(start,())]
            for power in range(1,7):
                branches = [(e[0],word+(e,)) for i,word in branches for e in rows[i]]
                pts = []
                for _,word in branches:
                    z = 0j
                    for e in reversed(word):
                        z = back(e,z)
                    if z:
                        assert fixed < abs(z) < 1
                        pts.append((abs(z),atan2(z.imag,z.real)))
                    else:
                        assert all(e[1] == 0 for e in word)
                    for e in word:
                        z = forward(e,z)
                    assert abs(z) < 1e-7
                assert len(pts) == len(branches)-1
                def spacing(slope):
                    t = sorted((p+slope*r) % (2*pi) for r,p in pts)
                    return min(v-u for u,v in zip(t, t[1:]+[t[0]+2*pi]))
                sep = max(spacing(k/31) for k in range(32))
                assert sep > 1e-11
    print("Projected paths: smooth cutoff mesh, disk centers and slanted strips through 6 steps.")


def phases():
    # Units are 1/200. Every endpoint has even coordinates on this grid.
    # Add one interior witness per connected open cell on [0,200).
    sites = (-50, 50)
    edges = {0, 200}
    for center in sites:
        edges.update((center + step) % 200 for step in (-80, -52, 52, 80))
    edges = sorted(edges)
    samples = []
    for left, right in zip(edges, edges[1:]):
        assert (left + right) % 2 == 0 and right > left
        samples.extend([left, (left + right)//2])
    states = []
    for phase in samples:
        row = []
        for site in sites:
            # Test closed supports, including potentially zero endpoints.
            visits = [(s, abs(phase + 200*s - site)) for s in range(-3, 4)
                      if abs(phase + 200*s - site) <= 80]
            assert len(visits) <= 1
            from_flat = bool(visits and visits[0][1] <= 52)
            row.append((from_flat, visits[0][0] if visits else None))
        states.append(row)
    triples = list(product((0, 1), repeat=3))
    winners = Counter()
    forced = set()
    early_wrong = 0
    for windows in product(states, repeat=3):
        good = []
        for label in triples:
            observations = [windows[s][label[s]] for s in range(3)]
            if all(hit for hit, _ in observations):
                good.append(label)
                tick = observations[2][1]
                # An earlier competing read in the same window must
                # have a different channel and cannot write this position.
                for competitor in triples:
                    previous = windows[2][competitor[2]][1]
                    if previous is not None and previous < tick:
                        assert competitor != label and competitor[2] != label[2]
                        early_wrong += 1
        assert good
        winners[len(good)] += 1
        if len(good) == 1:
            forced.add(good[0])
    assert len(forced) == 8 and early_wrong > 0
    assert len(samples) == 18 and sum(winners.values()) == 18**3
    assert winners == {1: 1000, 2: 2400, 4: 1920, 8: 512}
    print("Plateaus:", len(samples), "cells/axis,", sum(winners.values()),
          "triples, uncovered 0, unique-winner labels", len(forced))
    print("Good-channel histogram", sorted(winners.items()))


def wait_bounds():
    # Strongest possible contradiction immediately beyond each claimed
    # line. Slacks in m and n have positive slope already at D=10.
    assert 128 < 4*64  # (1/64)/4 <= 1/128
    assert 8*2*2 < 5*10      # 8/(10e) < 1/2, using e>5/2
    assert 60-8 < 55 and 87-8 < 100
    assert 120-83+1 <= 40 and 40 + 21 + 30 <= 100
    assert 73-12 > 50 and 87-73+1 < 16
    # Check slopes and intercepts at the minimal allowed D. They
    # increase with D. E*2^(m+1) controls the positive displacement.
    assert min(199*10, 160*10-100, 199*10-1, 198*10-56, 200*10-100) > 0
    assert 3*50-17 > 0 and (3*50-17)*2000+100*50-16 > 10
    tested = 0
    worst = None
    for D, h in product((10, 17, 127, 4096, 10**6), (2, 80, 500, 10**6, 10**40, 10**120)):
        J = 200*D
        K = 4*J+100
        # m at and just beyond the upper cutoff, with n=h.
        assert J*(h+1) - (D*(h+40)+100) == 199*D*h+160*D-100 > 0
        for extra in (1, 10**15):
            too_late = J*(h+1)+extra
            assert too_late - 40 - D*(h+40) > 51
            # m=h, test a forbidden first wait.
            too_early = J*(h+1)+extra
            log2_terminal = h+1 + D*(h+2) - too_early + 55
            assert log2_terminal == -((199*D-1)*h+198*D-56+extra) < 0
        for c, b in product((50, h+50), range(17)):
            n = c+b
            m = J*(n+1)
            # Actual input is added AFTER the gain at preparation.
            stale = -K*c+b+m
            assert stale <= -(3*c-17)*J-100*c+16 <= -10
            worst = stale if worst is None else max(worst, stale)
            for step in (0, 1, m//2, m-1):
                assert -K*c+b+1+step <= stale
                assert 1-m+step <= 0
            assert (1-m)+(m-1) == 0
            # Pointwise slack for the positive-part recursion up to
            # a crossing. The geometric sum is 2*((3/2)^m-1).
            if h <= 500:
                assert 2*(3**h-2**h) <= 2**(2*h+1)
            tested += 1
    assert 32+2**10 < 2**8*32  # 1/1024+1/32 < 1/4
    assert 2*7+22 < 8*7     # 1/16+pi/32 < 1/4
    assert 16+1 == 17 < 32
    assert worst == -270984 and tested == 1020
    print("Two-way delay and gain budgets:", tested,
          "corners through 10^120, max old-data exponent", worst)


def late_entry():
    """Fifty genuine cross-edge steps with zero final projection.

    Choose the cross-edge centre +1/2. For the negative edge, reflect
    both the base real axis and the first transverse axis. The other
    noncentral arrival, when present, can use -1/2 as transverse centre.
    The transverse calculation is a model for any small enough mu.
    """
    half = Fraction(1,2)
    for sign in (-1,1):
        z = [Fraction(0)]
        for _ in range(50):
            z.append(half+sign*z[-1]/16)
        z.reverse()
        assert all(7*half/8 < x < 9*half/8 for x in z[:-1])
        assert all(sign*16*(a-half)==b for a,b in zip(z,z[1:]))
        assert z[-1] == 0
        for small in (6, 18, 64):
            mu = Fraction(1,1<<small)
            w = Fraction(0)
            for _ in range(50):
                w = half+sign*mu*w
                assert 7*half/8 < w < 9*half/8
            assert 0 < w*mu**100 < Fraction(1,1<<600)
    print("Both edge signs: exact 50-step late-entry word, z=0 and 7/16<w<9/16.")


def slow_clocks():
    # Floating point adversarial envelopes, NOT orbits of the manifold.
    # First lose speed 40 steps after the early sample, just past 50.
    # Then use fastest and slowest hypothetical distances at entry to 120.
    # Only differences from the two bump centers enter the integration.
    D = 16

    def drift(gap, assistance):
        if abs(gap) >= 10:
            return 1.0
        loss = -expm1(-gap*gap/(100-gap*gap))
        return assistance+(1-assistance)*loss

    data = []
    for offset in (0.49, 0.055, 0.005, 0.001):
        t = 50 + offset
        n = 40
        while t < 84.5:
            t += drift(t-50, 0)
            n += 1
            assert n < 200000
        assert 84.5 <= t < 85.5
        lengths = []
        for fast in [True, False]:
            s = t
            m = 0
            while s < 120:
                s += 1
                m += 1
            # fast uses the upper distance envelope at the entry,
            # slow uses the lower envelope for all eight factors.
            log_d = min(0, D*(m+1)-n+55) if fast else -D*(n+40)
            while s < 166.5:
                # e2 cut off smoothly as a function of d^2, flat at 1.
                if log_d >= 0:
                    assist = 1.
                elif log_d < -510:
                    assist = 0.  # sub-resolution surrogate until growth
                else:
                    q = 2.0**(2*log_d)
                    assist = (-expm1(-q/(1-q)))**(1 if fast else 8)
                ds = drift(s-130, assist)
                assert 0 <= ds <= 1.000000000001
                s += ds
                m += 1
                log_d = min(0, log_d+1)
                assert m <= D*(n+40)+100
            assert n <= (D+1)*m+2*D+56
            lengths.append(m)
        assert lengths[0] <= lengths[1]
        data.append((n, *lengths))
    print("Scalar clock envelopes (n,fast m,slow m), numerical:", data)


def tails():
    # q<=1/2. Majorize the full differentiated wedge by the half-ratio
    # series. At M the tail after row M is bounded by (2M+6)/2^M
    # in units J H^(2(J+1)). Verify the telescoping identity at giant M.
    count = 0
    for D, bits in product((10, 35, 5000, 10**6), (1, 14, 75)):
        J = 200*D
        scale_bits = J.bit_length()+2*bits*(J+1)
        ell = bits*(J+1)+2  # log_2 L, one spare bit beyond strict threshold
        for m in (1, 2, J, J+1, 2*J+1, 10**6, 10**24, 10**120):
            lo = max(1, (m+J-1)//J-1)
            hi = J*(m+1)
            assert 1 <= lo <= hi and m <= J*(lo+1)
            assert lo == 1 or m > J*lo
            for n in (lo, (lo+hi)//2, hi):
                log_term = (1-m)*ell+bits*(n+m+1)
                assert log_term <= 2*bits*(J+1)-2*(m-1)
                if n == hi:
                    assert log_term == 2*bits*(J+1)-2*(m-1)
                count += 1
            assert 2*(2*m+6) - (2*(m+1)+6) == 2*(m+2)
            if m >= 10**24:
                assert scale_bits + (2*m+6).bit_length()-m <= -(m//2)
    # Direct check of the exact row sum on the complete admissible n range.
    for m in range(1, 97):
        J = 2000
        lo, hi = 1, J*(m+1)
        # Remove L^(1-m), choose H=2, sum 2^(n+m+1) over [lo,hi].
        row = (1 << (hi+m+2)) - (1 << (lo+m+1))
        assert 0 < row <= hi << ((J+1)*(m+1))
    print("C1 majorants:", count,
          "index tests, 96 exact rows, half-ratio tail < 2^(-M/2) at tested M>=10^24")


def jacobians():
    # Exact dyadic budgets. No attempt to evaluate L^{-K} in hardware.
    # Cross-block operator norms are bounded by 2^p. If the inverse of
    # the changed block has norm <=2^q, the inverse step costs <=2^(p+q+2).
    # Use independent test budgets for geometric constants the paper leaves free.
    bounds = []
    for D, h, geom in ((10, 1, 20), (67, 12, 85), (10**6, 75, 10**5)):
        J = 200*D
        ell = h*(J+1)+2
        K = 4*J+100
        # 1+256 L^2 <= 2^9 L^2. Sum the derivative bounds for up
        # to eight channels and allow |a'| per channel <= 2^(ell+geom).
        inv_reg = (K+2)*ell+9
        u = (6*J).bit_length()+2*h*(J+1)
        loss = []
        for simultaneous in range(9):
            reg_cross = 4 + max(ell+geom, u if simultaneous else 0)
            steps = ((geom, geom), (inv_reg, reg_cross), (1, geom), (geom, geom))
            loss.append(sum(p+q+2 for p,q in steps))
        assert max(loss) == loss[8]
        bounds.append(loss[8])
    print("Illustrative four-step norm budgets, sigma_min >= 2^-B, B =", bounds)

    # A 257-dimensional test with eight register channels. Use the worst
    # simultaneous shears even in windows where they cannot coexist.
    # Each off-diagonal term can dwarf its diagonal. Invert all basis
    # vectors up to the permutation symmetries of identical columns.
    # The clock column, all 64 position columns and each channel's 24
    # columns are represented. All inverses here have integer entries.
    nx, b, channels = 64, 24, 8
    nv = channels*b
    dim = 1+nx+nv
    assert dim == 257
    unit_x = [0]*nx
    unit_v = [0]*nv
    tests = [(1, unit_x, unit_v, 1), (0, [1]+[0]*(nx-1), unit_v, nx)]
    for i in range(channels):
        t = unit_v.copy()
        t[i*b] = 1
        tests.append((0, unit_x, t, b))
    assert sum(e[-1] for e in tests) == dim

    def div(x,k):
        assert x % (1 << k) == 0
        return x >> k

    worst_norm_sq = 0
    largest = 0
    for mask in range(1<<channels):
        rates = [(1 << (16+i)) * ((mask>>i)&1) for i in range(channels)]
        frob_sq = 0
        for clock, final_x, final_v, multiplicity in tests:
            # Backsolve in reverse order.
            mid = [(a-11*clock) << 5 for a in final_x]
            old_t = (clock-7*sum(mid)) << 1
            old_v = [(a-rates[i//b]*(old_t-sum(mid))) << 48
                     for i,a in enumerate(final_v)]
            read_cross = 13*(sum(old_v)-old_t)
            old_x = [(a-read_cross) << 3 for a in mid]
            # Reapply the actual four shears to check the result.
            delta = 13*(sum(old_v)-old_t)
            xx = [div(a,3)+delta for a in old_x]
            s = sum(xx)
            vv = [div(a,48) + rates[i//b]*(old_t-s) for i,a in enumerate(old_v)]
            tt = div(old_t,1)+7*s
            yy = [div(a,5)+11*tt for a in xx]
            assert (tt,yy,vv) == (clock,final_x,final_v)
            col = [old_t]+old_x+old_v
            frob_sq += multiplicity*sum(a*a for a in col)
            largest = max(largest, max(map(abs,col)))
        worst_norm_sq = max(worst_norm_sq, frob_sq)
    lower = (worst_norm_sq.bit_length()+1)//2
    upper = largest.bit_length()-1
    assert largest**2 <= worst_norm_sq <= 1 << (2*lower)
    assert 0 < upper < lower
    print(f"257D shear models, all 256 masks: 2^-{lower} <= min sigma_min <= 2^-{upper}")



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


def homology_and_graph():
    tensor_blocks()
    # Cellular choices per factor are the point and the two 2-cells.
    cells = Counter(2*sum(entry!=0 for entry in word)
                    for word in product(range(3), repeat=8))
    assert sum(cells.values()) == 6561
    half = Counter()
    for k,r in cells.items():
        assert r == comb(8,k//2)*(1 << (k//2))
        half[k] = half[k+1] = r
    for b in (24, 25, 5000):
        d = 65+8*b
        relative = Counter({d-k:r for k,r in half.items()})
        assert min(relative) > max(half)+1
        bdry = Counter({k:half[k]+relative[k+1] for k in range(d)})
        # The MV map from the boundary is the signed diagonal on the
        # low groups. Its kernel is the high group coming from the pair.
        total = Counter()
        for k in range(d+1):
            image = half[k]
            previous_kernel = bdry[k-1]-half[k-1]
            total[k] = 2*half[k]-image+previous_kernel
            assert total[k] == half[k]+relative[k]
        assert total[16] == bdry[16] == total[d-16] == 256
        assert sum(total.values()) == 26244
        assert all(total[k] == total[d-k] for k in total)
    # Compare the extreme eigenvalues in degree 16 and its dual degree.
    assert mul(lpower(8), lpower(-8)) == (1, 0)
    assert exact_positive(tuple(a-b for a,b in zip(lpower(8), lpower(7))))
    assert lpower(8) == (-377, 987)
    assert tuple(x+y for x,y in zip(lpower(8), lpower(-8))) == (2207, 0)
    print("Integral blocks: all 9 inverse products and characteristic polynomials exact.")
    print("Ranks W^8 / half / double:",sum(cells.values()),sum(half.values()),sum(total.values()))
    print("H_16 rank 256; rho = lambda^8, larger root of x^2 - 2207 x + 1.")
    # Path count p_0=2, p_1=5. Compare to 2 lambda^n via
    # lambda^n + lambda^(-n), using only integers.
    u,v = 1,1
    t0,t1 = 2,3
    for n in range(1,2049):
        u,v = 2*u+v,u+v
        count = u+v
        # 2 lambda^n = t1 + sqrt(t1^2-4).
        assert count < t1 + isqrt(t1*t1-4) + 1
        assert count <= t1 or (count-t1)**2 < t1*t1-4
        t0,t1 = t1,3*t1-t0
    print("Unsigned word bound checked through length 2048 (same after vertex exchange).")



if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    homology()
    homology_and_graph()
    path_counts()
    protocol()
    phases()
    wait_bounds()
    late_entry()
    tails()
    derivative_checks()
    jacobians()
    disk_checks()
    projected_paths()
    wait_examples()
    slow_clocks()
    print("PASS. Finite checks only. The geometric and entropy arguments are analytic.")
