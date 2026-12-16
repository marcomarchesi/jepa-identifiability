"""Independent exact audit, using only Hermite ladder operators and unshifted scores.

Each (d,i,j) indexes output d and He_i(x) He_j(y), weight i! j!.
Use finite isometric Taylor remainders, not convergence of an infinite series.
Run with Python 3.10+; no packages or project imports.
"""
from collections import defaultdict
from fractions import Fraction as Q
from math import factorial, isqrt


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def flow_step(p, w=False):
    """Apply v.grad or w.grad via He_n' = n He_(n-1), x He_n = He_(n+1)+n He_(n-1)."""
    result = defaultdict(int)
    for (d, i, j), a in p.items():
        if w:
            result[d, i, j+2] += a*i
            result[d, i-2, j+2] += a*i*(i-1)
            result[d, i-2, j] += a*i*(i-1)*j
            result[d, i+2, j] -= a*j
            result[d, i+2, j-2] -= a*j*(j-1)
            result[d, i, j-2] -= a*i*j*(j-1)
        else:
            result[d, i, j+1] += a*i
            result[d, i-2, j+1] += a*i*(i-1)
            result[d, i, j-1] -= a*i*j
            result[d, i+2, j-1] -= a*j
    return {key: val for key, val in result.items() if val}


def norm_bound(p):
    sq = sum(factorial(i)*factorial(j)*a*a for (_, i, j), a in p.items())
    return isqrt(sq)+1


def expansion(t, order, kappa=Q(-3, 5)):
    """Output the full polynomial, including identity, grouped by t-degree."""
    jets = [defaultdict(Q) for _ in range(order+1)]
    row = {(0, 1, 0): 1, (1, 0, 1): 1}
    error = Q(0)
    u = kappa*t*t
    for m in range(order//2+1):
        p = row
        scale = u**m/factorial(m)
        for n in range(order-2*m+1):
            for idx, value in p.items():
                jets[2*m+n][idx] += scale*value
            p = flow_step(p)
            scale *= t/(n+1)
        error += abs(scale)*norm_bound(p)
        row = flow_step(row, w=True)
    count = order//2+1
    return jets, error + abs(u)**count*norm_bound(row)/factorial(count)


def score(p, q, r, s):
    return sum(a*q.get((d, i, j), 0)*factorial(i)*factorial(j)*r**i*s**j
               for (d, i, j), a in p.items())


def verify_symbolic():
    jets, _ = expansion(Q(1), 4)
    # Only intersecting modes contribute, so i+j <= 3 for total time order <=4.
    # Substituting a=r(2r-1)/(2-r) and clearing (2-r)^3 gives degree <=6.
    # Seven distinct evaluations therefore prove the identities exactly.
    for n, p in enumerate(jets):
        require(all(i+j <= n+1 for _, i, j in p), 'degree bound')
    for k in range(3, 10):
        r = Q(k, 10)
        a = r*(2*r-1)/(2-r)
        predicted = r*(1-r*r)*(-47*r*r+124*r-72)/(50*(2-r)**2)
        actual = [sum(score(jets[j], jets[n-j], r, a) for j in range(n+1))
                  for n in range(5)]
        require(actual == [r+a, 0, 0, 0, predicted], 'quartic interpolation')
        if r > Q(1, 2):
            P, Qw = 2*r*(1-a*a), 2*a*(1-r*r)
            kappa = -(P/2+Qw)/(P+Qw)
            optimized, _ = expansion(Q(1), 4, kappa)
            value = sum(score(optimized[j], optimized[4-j], r, a) for j in range(5))
            target = r*r*(1-r*r)*(-2*r*r+11*r-8)/(2*(2-r)**2*(2*(1+a)+2*r-1))
            require(value == target and value >= predicted, 'optimized flow sample')
    print('Verified the full critical-curve expansion through order 4.')


def interval(t, r, s, order):
    jets, error = expansion(t, order)
    poly = defaultdict(Q)
    for p in jets:
        for idx, value in p.items():
            poly[idx] += value
    # T is contractive; ||h|| = sqrt(2), ||poly|| <= sqrt(2)+error.
    center = score(poly, poly, r, s)-r-s
    radius = (3+error)*error
    return center-radius, center+radius


if __name__ == '__main__':
    verify_symbolic()
    r, s, t = Q(9, 10), Q(163637, 250000), Q(37, 1000)
    require(s > r*(2*r-1)/(2-r), 'strictly above Hessian threshold')
    low, high = interval(t, r, s, 22)
    require(Q(21358, 10**14) < low <= high < Q(21360, 10**14), 'witness')
    print('Exact bounds on S(h)-r-s: (21358, 21360) / 10^14')
