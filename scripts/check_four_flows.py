"""Exact finite-time lower bound on the global threshold at r=9/10."""
from collections import defaultdict
from fractions import Fraction as Q
from math import factorial, isqrt
from check_quartic import V, W, derive, expand, form

# Hamiltonian streams -He_3(x) and -x He_2(y), respectively.
H = ({(3, 1): 1, (1, 1): -3}, {(4, 0): -1, (2, 0): 6, (0, 0): -3})
Z = ({(1, 3): 1, (1, 1): -3},
     {(2, 2): -1, (0, 2): 1, (2, 0): 1, (0, 0): -1})
# Pull back coordinates through the outermost flow first.
STAGES = [(H, Q(-2, 5), 3), (Z, Q(23, 50), 3), (W, Q(-3, 5), 2), (V, 1, 1)]


def hermite(p):
    result = defaultdict(Q)
    for (i, j), c in p.items():
        for u, a in expand(i):
            for v, b in expand(j):
                result[u, v] += c*a*b
    return result


TUNED = [(H, Q(-34, 100), 3), (Z, Q(45, 100), 3), (W, Q(-592, 1000), 2), (V, 1, 1)]


def polynomial(d, t, order, stages=STAGES):
    terms = [{(1-d, d): 1}] + [{} for _ in range(order)]
    error = Q(0)
    for field, scale, power in stages:
        updated = [defaultdict(Q) for _ in terms]
        for n, p in enumerate(terms):
            if not p:
                continue
            count = (order-n)//power + 1
            for j in range(count):
                factor = Q(scale**j, factorial(j))
                for idx, c in p.items():
                    updated[n+power*j][idx] += c*factor
                p = derive(p, field)
            # p is now the first omitted derivative. Bound its Gaussian norm.
            b = hermite(p)
            norm_up = 1 + isqrt(int(form(b, b, 1, 1)))
            error += norm_up*abs(scale)**count*t**(n+power*count)/factorial(count)
        terms = updated
    displacement = defaultdict(Q)
    for n in range(1, order+1):
        for idx, c in terms[n].items():
            displacement[idx] += c*t**n
    return hermite(displacement), error


def verify(s, t, stages, units):
    r = Q(9, 10)
    gain = error = norm_squared = Q(0)
    for d, shift in enumerate((r, s)):
        p, remainder = polynomial(d, t, 30, stages)
        error += remainder
        gain += form(p, p, r, s, shift)
        norm_squared += sum(c*c*factorial(i)*factorial(j)*(r**i*s**j-shift)**2
                            for (i, j), c in p.items())
    if not (error < Q(67, 10**9) and gain > Q(units+41, 10**10)
            and norm_squared < Q(3, 100)**2
            and gain - 2*Q(3, 100)*error - error**2 > Q(units, 10**10)):
        raise ArithmeticError('four-flow bounds failed')
    print(f'Four flows at r=0.90, s={s}: exact gain > {units}/10^10')


if __name__ == '__main__':
    verify(Q(654562, 10**6), Q(77, 1000), STAGES, 6)
    verify(Q(654563, 10**6), Q(78, 1000), TUNED, 16)
