"""Exact arithmetic audit for the two Gaussian flows. No floating-point decisions."""
from collections import defaultdict
from fractions import Fraction as F
from math import factorial as fac, isqrt
from functools import cache

R, A, K = F(9, 10), F(36, 55), F(-3, 5)
# Monomial dictionary keys are powers of x and y.
V = ({(1, 1): 1}, {(0, 0): 1, (2, 0): -1})
W = ({(1, 2): 1, (1, 0): -1}, {(0, 1): 1, (2, 1): -1})


def derive(p, field):
    out = defaultdict(int)
    for (i, j), c in p.items():
        for d, n in enumerate((i, j)):
            if n:
                for (a, b), v in field[d].items():
                    out[i+a-(d == 0), j+b-d] += n*c*v
    return {idx: c for idx, c in out.items() if c}


@cache
def powers(d, i, j):
    if i:
        return derive(powers(d, i-1, j), V)
    if j:
        return derive(powers(d, 0, j-1), W)
    return {(1-d, d): 1}


@cache
def expand(n):
    # x^n in probabilists' unnormalized Hermites
    return [(n-2*k, fac(n)//(2**k*fac(k)*fac(n-2*k))) for k in range(n//2+1)]


@cache
def hermites(d, i, j):
    out = defaultdict(int)
    for (a, b), c in powers(d, i, j).items():
        for u, x in expand(a):
            for v, y in expand(b):
                out[u, v] += c*x*y
    return {idx: c for idx, c in out.items() if c}


def form(p, q, r, s, shift=0):
    return sum(c*q.get((i, j), 0)*fac(i)*fac(j)*(r**i*s**j-shift)
               for (i, j), c in p.items())


@cache
def norm_up(i, j):
    n = sum(form(hermites(d, i, j), hermites(d, i, j), 1, 1) for d in (0, 1))
    return isqrt(n)+1


def jet(d, n):
    out = defaultdict(F)
    for j in range(n//2+1):
        i = n-2*j
        for idx, c in hermites(d, i, j).items():
            out[idx] += c*K**j/(fac(i)*fac(j))
    return dict(out)


def coefficient(n):
    # Direct expansion of S itself, including the linear/degree-n cross terms.
    return sum(form(jet(d, i), jet(d, n-i), R, A)
               for d in (0, 1) for i in range(n+1))


def certify(t, s, N):
    J = N//2
    error = abs(K*t*t)**(J+1)*norm_up(0, J+1)/fac(J+1)
    for j in range(J+1):
        i = N-2*j+1
        error += abs(K)**j*t**(i+2*j)*norm_up(i, j)/(fac(i)*fac(j))
    gain = 0
    for d in (0, 1):
        p = defaultdict(F)
        for n in range(1, N+1):
            for idx, c in jet(d, n).items():
                p[idx] += c*t**n
        gain += form(p, p, R, s, (R, s)[d])
    # The shifted operator has norm <= 1 and ||h-id|| <= 2 sqrt(2) < 3.
    return gain, error, gain-error*(6+error)


if __name__ == '__main__':
    assert A == R*(2*R-1)/(2-R)
    coeffs = [coefficient(i) for i in range(1, 5)]
    print('Direct score coefficients:', *coeffs)
    assert coeffs == [0, 0, 0, F(26163, 6050000)]
    t, s = F(37, 1000), F(163637, 250000)
    gain, error, lower = certify(t, s, 16)
    assert s > A and 2*R*R-R-(2-R)*s < 0
    assert gain > F(213, 10**12) and error < F(1, 10**13)
    assert lower > F(2, 10**10)
    print('Above boundary:', R, s, 'time:', t, 'gain > 2/10^10')
