"""Bound the displaced score using Taylor remainders paired with a reverse test."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import factorial, isqrt
from check_four_flows import H, Z, W, V, derive, expand, form, hermite

STAGES = [(H, Q(-329,1000), 3), (Z, Q(4515,10000), 3),
          (W, Q(-5905,10000), 2), (V, Q(1), 1)]
T = Q(92, 1000)
R, S = Q(9,10), Q(654566, 10**6)


def norm(b):
    square = form(b, b, 1, 1)
    return Q(isqrt(int(square*10**40))+1, 10**20)


@cache
def he(n):
    # Alternating signs invert the monomial to Hermite expansion.
    return {j: (-1)**i*c for i,(j,c) in enumerate(expand(n))}


def monomials(b):
    out = defaultdict(Q)
    for (i,j), value in b.items():
        for a,u in he(i).items():
            for c,v in he(j).items():
                out[a,c] += value*u*v
    return out


def step(terms, stage, order):
    field, scale, power = stage
    updated = [defaultdict(Q) for _ in range(order+1)]
    residuals, pieces = [], []
    for n, poly in enumerate(terms):
        if not poly:
            continue
        count = (order-n)//power + 1
        for j in range(count):
            factor = scale**j/factorial(j)
            degree = n+power*j
            for key, value in poly.items():
                updated[degree][key] += value*factor
            # Retain individual terms for intermediate times along the flow.
            pieces.append((poly, abs(factor)*T**degree))
            poly = derive(poly, field)
        weight = abs(scale)**count*T**(n+count*power)/factorial(count)
        residuals.append((hermite(poly), weight))
    return updated, residuals, pieces


def bounds():
    error = gain = cross = Q(0)
    for d, shift in enumerate((R, S)):
        terms = [{(1-d,d): Q(1)}]
        errors = []
        for stage in STAGES:
            terms, omitted, _ = step(terms, stage, 24)
            errors.append(omitted)
        displacement = defaultdict(Q)
        for n in range(1, len(terms)):
            for key, value in terms[n].items():
                displacement[key] += value*T**n
        p = hermite(displacement)
        gain += form(p, p, R, S, shift)
        test = {(i,j): v*(R**i*S**j-shift) for (i,j),v in p.items()}
        tail = norm({idx:v for idx,v in test.items() if sum(idx)>6})
        adjoint = [monomials({idx:v for idx,v in test.items() if sum(idx)<=6})]
        for (field, scale, power), omitted in reversed(list(zip(STAGES, errors))):
            adjoint, lost, pieces = step(adjoint, (field, -scale, power), 10)
            tail += sum(weight*norm(poly) for poly,weight in lost)
            tests = [(hermite(poly), coeff) for poly,coeff in pieces]
            for poly, weight in omitted:
                error += weight*norm(poly)
                cross += weight*(norm(poly)*tail+sum(
                    coeff*abs(form(y, poly, 1, 1)) for y,coeff in tests))
    return gain, error, cross


if __name__ == '__main__':
    gain, error, cross = bounds()
    if not (gain > Q(50,10**11) and error < Q(69,10**7) and
            cross < Q(16,10**11) and gain-2*cross-error**2 > Q(13,10**11)):
        raise ArithmeticError('adjoint certificate failed')
    print('r=.90, s=.654566: exact four-flow gain > 1.3e-10')
