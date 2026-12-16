"""Rational enclosures for the two-dimensional upper bound in paper/upper.tex."""
from fractions import Fraction as F
from math import factorial, isqrt

R, S = F(9, 10), F(141, 200)
M, L = F(15, 41), F(5, 41)
SCALE = 10**12


def root_lo(x):
    """Exact floor of sqrt(x) on a rational grid."""
    return F(isqrt(int(x*SCALE**2)), SCALE)


def root_hi(x):
    return root_lo(x) + F(1, SCALE)


def check_normal():
    # Machin identity, with alternating upper and lower sums for arctan.
    def atan(x, n):
        return sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(n+1))

    a, b = F(1, 5), F(1, 239)
    pi_lo = 16*atan(a, 11) - 4*atan(b, 10)
    pi_hi = 16*atan(a, 10) - 4*atan(b, 11)
    lo, hi = root_lo(1/(2*pi_hi)), root_hi(1/(2*pi_lo))
    # Alternating series at x=1/2, also integrated from zero to 1/2.
    terms = [F(-1, 8)**j/factorial(j) for j in range(10)]
    integrals = [t/(4*j+2) for j, t in enumerate(terms)]
    p, q = F('0.35206'), F('0.30854')
    assert p < lo*sum(terms) < hi*sum(terms[:-1]) < F('0.35207')
    assert F('0.30853') < F(1, 2)-hi*sum(integrals[:-1])
    assert F(1, 2)-lo*sum(integrals) < q
    return p, q


def check():
    assert 0 < R*(2*R-1)/(2-R) < S < 2*R**2-R < R
    c = (R-S)/3+S-R**3
    assert c == F('0.041') and min(S-R**4, S*(1-R), (R-S)/3) > c
    assert 2*R**2-R-S == M*c and L == M/3
    p, q = check_normal()
    cut, mid = F('.28'), F('.34')
    for z in ((1-M)/2, F(1)):
        lhs = p*root_lo(z)-q*(1-root_lo(1-cut*(2*z+M)))/root_lo(cut)
        rhs = root_hi(L*(q*(1-q)-p*p))
        assert lhs > F('.105') > rhs
    d, e = root_lo(F(6)), root_hi(F(6))
    # Bound both positive terms of the quadrature independently from above.
    for tau, left, right, threshold in [
        (F(4, 5), cut, mid, F('1.251')),
        (F(1), mid, F(1, 2), F('1.365')),
    ]:
        bound = ((F(1, 2)+1/d)*root_hi(1+tau**2*(3-d))
                 + (F(1, 2)-1/e)*root_hi(1+tau**2*(3+e)))
        assert bound < threshold
        for x in (left, right):
            assert root_lo(1-(1+L)*x)+tau*root_lo(x) > threshold
    print('Half-space upper bound at r=9/10, s=141/200: all rational checks passed.')


if __name__ == '__main__':
    check()
