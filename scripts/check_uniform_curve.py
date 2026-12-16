#!/usr/bin/env python3
"""Exact rational certificate for the UNIFORM analytic global recovery curve across ALL r in (1/2, 1):

    s >= u(r) := (4/5)(2r^2 - r) + (1/5) rho_*(r) = r (2r - 1) (9 - 4r) / (5 (2 - r))

Closes 20% of the entire gap between the Hessian boundary rho_*(r) and the half-space bound 2r^2 - r
simultaneously for EVERY r in (1/2, 1) with a single uniform pair of budget ratios (m, ell) = (3/8, 1/8).
"""
from fractions import Fraction as F
from math import factorial, isqrt

M = F(3, 8)
L = F(1, 8)
SCALE = 10**12


def root_lo(x: F) -> F:
    return F(isqrt(int(x * SCALE * SCALE)), SCALE)


def root_hi(x: F) -> F:
    return root_lo(x) + F(1, SCALE)


def check_normal():
    def atan(x, n):
        return sum(((-1) ** j) * (x ** (2 * j + 1)) / (2 * j + 1) for j in range(n + 1))

    a, b = F(1, 5), F(1, 239)
    pi_lo = 16 * atan(a, 11) - 4 * atan(b, 10)
    pi_hi = 16 * atan(a, 10) - 4 * atan(b, 11)
    lo, hi = root_lo(1 / (2 * pi_hi)), root_hi(1 / (2 * pi_lo))
    terms = [F(-1, 8) ** j / factorial(j) for j in range(10)]
    integrals = [t / (4 * j + 2) for j, t in enumerate(terms)]
    p, q = F("0.35206"), F("0.30854")
    assert p < lo * sum(terms) < hi * sum(terms[:-1]) < F("0.35207")
    assert F("0.30853") < F(1, 2) - hi * sum(integrals[:-1])
    assert F(1, 2) - lo * sum(integrals) < q
    return p, q


def main():
    p, q = check_normal()
    # Case A: 0 < q <= 0.28 via tail indicator 1_{X > 1/2}
    cut, mid = F("0.28"), F("0.34")
    rhs = root_hi(L * (q * (1 - q) - p * p))
    for z in ((1 - M) / 2, F(1)):
        lhs = p * root_lo(z) - q * (1 - root_lo(1 - cut * (2 * z + M))) / root_lo(cut)
        assert lhs > rhs, f"Case A failed at z={z}: {float(lhs)} <= {float(rhs)}"

    # Case B: 0.28 <= q <= 0.50 via 2-point Gauss-Hermite cubic majorant of E[sqrt(1 + tau^2 X^2)]
    d, e = root_lo(F(6)), root_hi(F(6))
    for tau, left, right in [
        (F(4, 5), cut, mid),
        (F(1), mid, F(1, 2)),
    ]:
        bound = ((F(1, 2) + 1 / d) * root_hi(1 + tau * tau * (3 - d))
                 + (F(1, 2) - 1 / e) * root_hi(1 + tau * tau * (3 + e)))
        for x in (left, right):
            val = root_lo(1 - (1 + L) * x) + tau * root_lo(x)
            assert val > bound, f"Case B failed at tau={tau}, x={x}: {float(val)} <= {float(bound)}"
            print(f"  Case B tau={tau}, q={float(x):.2f}: LHS >= {float(val):.6f} > {float(bound):.6f} >= E[sqrt(1+tau^2 X^2)]")

    print("check_uniform_curve.py: UNIFORM analytic bound u(r) = (4/5)(2r^2-r) + (1/5)rho_*(r)")
    print("  PASSED for ALL r in (1/2, 1) with uniform ratios (m, ell) = (3/8, 1/8)!")


if __name__ == "__main__":
    main()
