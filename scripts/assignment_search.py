"""Directional linear assignments for the finite Hermite objective.

Floating-point cross-check and demonstration. This does not certify a
population threshold. The analytical covering bound is in paper/threshold.tex.
"""
from itertools import permutations, product
from math import factorial, sqrt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import eval_hermitenorm, ndtri


def cells(side, degree, r, s):
    """Return weighted input moments and output centroids in identical cells."""
    if not 0 < s <= r < 1 or degree < 1 or side < 2:
        raise ValueError('need 0<s<=r<1, degree>=1, side>=2')
    x = ndtri(np.arange(1, side)/side)
    density = np.exp(-x*x/2)/sqrt(2*np.pi)
    means = [np.ones(side)]
    for k in range(1, degree+1):
        edge = density*eval_hermitenorm(k-1, x)/sqrt(factorial(k))
        means.append(-side*np.diff(np.r_[0., edge, 0.]))
    indexes = [(k-j, j) for k in range(1, degree+1) for j in range(k+1)]
    feats = np.stack([sqrt(r**i*s**j)*np.outer(means[i], means[j]).ravel()
                      for i, j in indexes], axis=1)
    return feats, np.array(list(product(means[1], repeat=2)))


def score(feats, centers):
    return np.sum((feats.T @ centers/len(feats))**2)


def directions(rows, resolution):
    # The centroid square permits only signed column permutations.
    # Keep the lexicographically positive, ordered representatives.
    zero = (0,)*rows
    cols = [v for v in product(range(-resolution, resolution+1), repeat=rows)
            if v >= zero]
    for i, a in enumerate(cols):
        for b in cols[:i+1]:
            if max(map(abs, a+b)) == resolution:
                yield np.array([a, b], dtype=float).T


def solve(feats, centers, resolution):
    if resolution < 1:
        raise ValueError("resolution must be positive")
    feats = feats[:, np.any(feats != 0, axis=0)]
    rows = feats.shape[1]
    eta = (2*rows-1)/(4*resolution**2)
    if eta >= 1:
        raise ValueError('increase direction resolution')
    best = support = count = 0
    for w in directions(rows, resolution):
        weights = (feats @ w) @ centers.T
        i, j = linear_sum_assignment(weights, maximize=True)
        best = max(best, score(feats[i], centers[j]))
        support = max(support, weights[i, j].mean()/np.linalg.norm(w))
        count += 1
    return best, min(support**2/(1-eta), np.sum(np.mean(feats**2, axis=0))
                     * np.mean(centers[:, 0]**2)), count


if __name__ == '__main__':
    # Compare against all 24 permutations, including a nonlinear truncation.
    for degree, resolution in [(1, 4), (2, 2)]:
        f, z = cells(2, degree, .9, .69)
        exact = max(score(f, z[list(p)]) for p in permutations(range(4)))
        lower, upper, _ = solve(f, z, resolution)
        if not lower-1e-12 <= exact <= upper+1e-12:
            raise ArithmeticError('directional bounds failed')
        print(f'4 cells, degree {degree}: exhaustive {exact:.9f} in [{lower:.9f}, {upper:.9f}]')
    for side in (4, 8, 16):
        f, z = cells(side, 1, .9, .69)
        lower, upper, count = solve(f, z, 4)
        if abs(lower-upper) > 1e-11:
            raise ArithmeticError('linear benchmark')
        print(f'{side**2} cells, degree 1: {count} assignments, score {lower:.9f}')

    # Reduced nonlinear benchmark keeping X, Y and H2(X). A 3x3 grid
    # has 9! feasible assignments, still small enough to check exhaustively.
    for side in (3, 4, 8):
        f, z = cells(side, 2, .9, .69)
        f = f[:, :3]
        lower, upper, count = solve(f, z, 3)
        if side == 3:
            exact = max(score(f, z[list(p)]) for p in permutations(range(9)))
            if not lower-1e-12 <= exact <= upper+1e-12:
                raise ArithmeticError('nonlinear cross-check')
            print(f'9 cells, 3 modes: exhaustive {exact:.9f}')
        print(f'{side**2} cells, 3 modes: {count} assignments, [{lower:.9f}, {upper:.9f}]')
