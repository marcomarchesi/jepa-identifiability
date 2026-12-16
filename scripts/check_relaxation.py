"""Rational obstruction to the one-threshold half-space relaxation."""
from fractions import Fraction as Q
from math import comb, factorial
from functools import cache
from check_projection import normal

A, B, W = Q(654,1000), Q(104,1000), Q(6,5)
R, S = Q(9,10), Q(6653,10000)
ORDER = 9
GRID = 10**20


@cache
def exponential(x):
    """Enclose exp(-x) for x>=0 by argument reduction and directed squaring."""
    if x < 0:
        raise ArithmeticError("negative exponent argument")
    if x > 1:
        a, b = exponential(x/2)
        return Q(a*a*GRID//1, GRID), Q(-(-b*b*GRID//1), GRID)
    terms = [(-x)**j/factorial(j) for j in range(23)]
    return sum(terms[:-1]), sum(terms)


def frequencies():
    # exp(i A x) times the Taylor polynomial of exp(-i B sin(W x)).
    out = {}
    for j in range(ORDER+1):
        for k in range(j+1):
            f = A+(2*k-j)*W
            out[f] = out.get(f, 0)+comb(j,k)*(-1)**k*(B/2)**j/factorial(j)
    return out


def score(z):
    # For a and b of frequency units, use the Gaussian characteristic function.
    lower = upper = Q(0)
    coeff = frequencies()
    for a, ca in coeff.items():
        for b, cb in coeff.items():
            weight = ca*cb*z*(1+z*a*b)
            lo, hi = exponential((a*a+b*b-2*z*a*b)/2)
            lower += min(weight*lo, weight*hi)
            upper += max(weight*lo, weight*hi)
    err = B**(ORDER+1)/factorial(ORDER+1)
    derr = A*err + B*W*B**ORDER/factorial(ORDER)
    pad = err*(2+err)+derr*(2*(A+B*W)+derr)
    return lower-pad, upper+pad


def verify():
    low, high = score(1)
    neg, neg_high = score(-1)
    m_low = 1-(high-neg)/2
    m_high = 1-(low-neg_high)/2
    gain = score(R)[0]-R-S*(high-1+(1-R)*m_high)
    if not (Q('1.35') < low <= high < Q('1.36') and
            Q('.12') < m_low <= m_high < Q('.14') and
            (high+neg_high)/2 < 1-m_high and gain > Q(9,10**6)):
        raise ArithmeticError((float(low),float(m_high),float(gain)))
    # theta(2) in [1.204,1.412], so sin(theta(2)) exceeds 0.93.
    x = 2*A-B
    y = 2*A+B
    if not (x-x**3/6+x**5/120-x**7/5040 > Q('.93') and y < Q('1.5')):
        raise ArithmeticError("angle")
    p, _, _, tail = normal(Q(2))
    _, P, T, _ = normal(Q(168,100))
    if not (2*tail < T and 2*p*Q('.93') > P):
        raise ArithmeticError("two-tail test")
    print('s=.6653: relaxed advantage > 9e-6. Two-tail test excludes this profile.')


if __name__ == '__main__':
    verify()
