"""Rational interval certificate for the two-dimensional projection bound.
Run with standard Python. No floating-point decision enters the proof.
"""
from fractions import Fraction as F
from functools import cache
from math import factorial, isqrt

r, s = F(9, 10), F(69, 100)
c, budget = (r-s)/3 + s-r**3, 2*r*r-r-s
scale = 10**14


def lo(x):
    return F(isqrt(int(x * scale**2)), scale)


def hi(x):
    return lo(x) + F(1, scale)


def delta(k):
    return r-s+k*(s-r**k)-3*c*(k-1)/2


def atan(x, n):
    return sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(n+1))


a, b = F(1, 5), F(1, 239)
pmin = lo(1/(2*(16*atan(a, 12)-4*atan(b, 13))))
pmax = hi(1/(2*(16*atan(a, 13)-4*atan(b, 12))))


def down(x):
    return F(x*scale//1, scale)


@cache
def normal(x):
    """Lower/upper density and upper-tail enclosures for 0 <= x <= 6."""
    if not 0 <= x <= 6:
        raise ValueError(x)
    terms = [(-x*x/2)**k/factorial(k) for k in range(96)]
    ints = [v*x/(2*k+1) for k, v in enumerate(terms)]
    return (down(pmin*sum(terms)), -down(-pmax*sum(terms[:-1])),
            down(F(1, 2)-pmax*sum(ints[:-1])),
            -down(-F(1, 2)+pmin*sum(ints)))


@cache
def chord(i):
    x, y = F(i, 32), F(i+1, 32)
    _, px, _, tx = normal(x)
    py, _, ty, _ = normal(y)
    # Upper bounds for integrals of the two nonnegative linear hat functions.
    mass = tx-ty
    moment_hi = px-py
    moment_lo = normal(x)[0]-normal(y)[1]
    mass_lo = normal(x)[2]-normal(y)[3]
    return (y*mass-moment_lo)*32, (moment_hi-x*mass_lo)*32


@cache
def support(t, u):
    # Integrate piecewise chords of ||e+tXf||, plus the triangle bound outside.
    vals = []
    for i in range(193):
        z = t*i/32
        vals.append(hi(1+z*z+2*z*u)+hi(1+z*z-2*z*u))
    total = 2*(normal(F(6))[3]+t*normal(F(6))[1])
    for i in range(192):
        left, right = chord(i)
        total += left*vals[i]+right*vals[i+1]
    return total


def ramp(q, x):
    p, P, tail, T = normal(x)
    deficit = max(0, 2*tail-2*(P-x*tail)/lo(q))
    if not deficit:
        return F(0)
    norm = 2*((1+x*x)*T-x*p)-4*tail**2
    cubic = 2*x*x*P*P/3
    cost = norm/delta(6)+cubic*(1/delta(4)-1/delta(6))
    if cost <= 0:
        raise ArithmeticError('invalid ramp variance')
    return deficit**2/cost


# Upper q endpoint (thousandths), ramp cutoff, test length and cosine (hundredths).
TESTS = [(60,300,42,95),(100,300,52,95),(150,280,60,90),
         (190,250,68,85),(220,225,75,80),(245,210,80,80),
         (260,195,83,75),(280,185,88,70),(300,172,95,70),
         (320,162,100,65),(340,150,107,55),(360,140,115,50),
         (380,130,125,40),(400,120,137,30),(420,112,155,15),
         (500,100,175,0)]


def margin(i):
    q0, q1 = F(i, 1000), F(i+1, 1000)
    x, t, u = (F(v, 100) for v in next(row[1:] for row in TESTS if i < row[0]))
    ell = (budget-ramp(q0, x))/(3*c)
    if ell < 0:
        return -ell
    amin = 1-(1+ell)*q1
    h = lo(max(0, (1-2*ell)*(1-(2+3*ell)*q1)*q0/2))
    h = min(h, u*lo(amin*q0))
    cross = u*h+lo((1-u*u)*(amin*q0-h*h))
    return amin+t*t*q0+2*t*cross-support(t, u)**2


def check():
    if not (c == F(31, 1000) and budget == F(3, 100) and
            s*(1-r) > 3*c/2 and r-s > 3*c and
            0 < delta(4) < delta(6) and s-r**4*(5*r-4) > 3*c/2):
        raise ArithmeticError('cost factors')
    gaps = [margin(i) for i in range(10, 500)]
    if min(gaps) <= 0:
        raise ArithmeticError('failed cells', [i for i,g in enumerate(gaps, 10) if g <= 0])
    print('r=.90, s=.69: 490 certified intervals. Minimum positive test margin >',
          int(min(gaps)*10**6)-1, 'millionths.')


if __name__ == '__main__':
    check()
