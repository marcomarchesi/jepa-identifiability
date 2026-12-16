"""Discover step multipliers for paper/matrix.tex. Exact replay is mandatory.

Usage: python3 scripts/search_matrix.py 0.667 /tmp/candidate.json
The solver may choose different subdivisions on different machines.
"""
import argparse
import json
from itertools import product
from math import comb, factorial
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, eval_hermitenorm
from check_matrix import verify


DIM = 8

def cell_moments():
    x = np.linspace(-5, 5, 41)
    density = np.exp(-x*x/2)/np.sqrt(2*np.pi)
    moments = [np.diff(ndtr(x))]
    for n in range(1, 2*DIM-1):
        moments.append(-np.diff(density*eval_hermitenorm(n-1, x))/np.sqrt(float(factorial(n))))
    result = np.zeros((40, DIM, DIM))
    for i, j in product(range(DIM), repeat=2):
        for k in range(min(i, j)+1):
            n = i+j-2*k
            weight = comb(i,k)*comb(j,k)*factorial(k)*np.sqrt(
                factorial(n)/factorial(i)/factorial(j))
            result[:, i, j] += weight*moments[n]
    return result


CELLS = cell_moments()
MASS = CELLS[:, 0, 0]



def candidate(s, point):
    """Maximize a smooth approximation of the smallest eigenvalue at point."""
    rank = len(point)
    D = np.diag([1., .5, 2/3, 1.5][:rank])
    SCALE = np.diag([1., 1., np.sqrt(2.), np.sqrt(6.)][:rank])
    k = np.arange(1, DIM+1)
    e = .9-s+(DIM+1)*(.9*s-.9**(DIM+1))
    direction = SCALE @ point / np.sqrt(point @ D @ point)
    penalty = np.diag(np.where(k > rank, k, 0.))
    penalty[:rank, :rank] = np.outer(direction, direction)
    shift = np.diag(.9-s+k*(s-.9**k)-e)

    def kernel(z):
        return np.linalg.inv(np.eye(DIM)+np.einsum('i,ijk->jk', -z/(e+z), CELLS))

    def objective(y, temperature):
        g = y[-1]
        z = y[:-1]+(g-y[:-1]@MASS)/MASS.sum()
        inv = kernel(z)
        eigen, basis = np.linalg.eigh(e*inv + shift - g*penalty)
        weights = np.exp(-(eigen-eigen[0])/temperature)
        density = (basis*(weights/weights.sum()))@basis.T
        dz = (e/(e+z))**2*np.einsum('ijk,jk->i', CELLS, inv@density@inv)
        dg = -(penalty*density).sum()
        gradient = np.r_[dz-MASS*dz.sum()/MASS.sum(), dg+dz.sum()/MASS.sum()]
        return -eigen[0]+temperature*np.log(weights.sum()), -gradient

    y = np.zeros(41)
    for temperature in [1e-3, 1e-5]:
        y = minimize(objective, y, args=(temperature,), jac=True, method='L-BFGS-B',
                     bounds=[(s-.9, 4)]*40+[(0, .1*s)],
                     options={'ftol': 1e-11, 'maxiter': 85}).x
    g = np.clip(np.ceil(y[-1]*1e8), 1, .1*s*1e8).round()/1e8
    z = np.round(y[:-1]+(y[-1]-y[:-1]@MASS)/MASS.sum(), 8)
    z -= np.ceil((z@MASS-g+2e-10)*1e8)/1e8
    if z.min() < s-.9:
        return None
    K = e*kernel(z)+shift
    K[rank:, rank:] -= g*penalty[rank:, rank:]
    if np.linalg.eigvalsh(K)[0] <= 0:
        return None
    R = D-g*SCALE@np.linalg.inv(K)[:rank,:rank]@SCALE
    return R, np.rint(np.r_[g,z]*1e8).astype(int).tolist()


class Pool:
    """Cache candidate multipliers. Save only ones used in the final tree."""
    def __init__(self, s):
        self.s = s
        self.matrices = None
        self.rows = []

    def cover(self, points, midpoint, optimize):
        pairs = np.einsum('ij,kl->ikjl', points, points).reshape(-1, len(midpoint)**2)
        if self.rows:
            values = self.matrices[:len(self.rows)]
            # A positive corner-pair test implies a positive midpoint test.
            top = values @ (midpoint[:,None]*midpoint).ravel()
            idx = np.flatnonzero(top > 1e-8)
            if len(idx):
                scores = (values[idx]@pairs.T).min(axis=1)
                if scores.max() > 1e-8:
                    return int(idx[scores.argmax()])
        if optimize:
            result = candidate(self.s, midpoint)
            if result and midpoint@result[0]@midpoint > 1e-7:
                if self.matrices is None:
                    self.matrices = np.empty((512, len(midpoint)**2))
                if len(self.rows) == len(self.matrices):
                    self.matrices = np.resize(self.matrices, (2*len(self.rows), len(midpoint)**2))
                self.matrices[len(self.rows)] = result[0].ravel()
                self.rows.append(result[1])
                if (result[0].ravel()@pairs.T).min() > 1e-8:
                    return len(self.rows)-1
        return None


def search(s, limit):
    coarse, fine = Pool(s), Pool(s)
    tree = []

    def band(points, mid, x, y, depth=0):
        # Bisect the fourth coordinate at fixed first-three-coordinate box.
        vertices = np.array([np.r_[v, u] for u in (x, y) for v in points])
        z = (x+y)/2
        index = fine.cover(vertices, np.r_[mid, z], 2 <= depth < 8)
        if index is not None or depth >= 8:
            return index
        left = band(points, mid, x, z, depth+1)
        if left is None:
            return None
        right = band(points, mid, z, y, depth+1)
        return [left, right] if right is not None else None

    def visit(a, b, depth=0):
        if len(tree) >= limit or depth > 12:
            raise ArithmeticError(f'cover incomplete at {a}, {b}')
        if a[0] == b[0] == 1 and b[1] <= 1/256 and max(abs(b[2]), abs(a[2])) <= 1/256:
            tree.append(-1)
            return
        points = np.array(list(product(*[sorted(set(ab)) for ab in zip(a,b)])))
        mid = (a+b)/2
        index = coarse.cover(points, mid, depth <= 4 or
                             (mid[0] == 1 and np.linalg.norm(mid[1:]) < .42))
        if index is not None:
            tree.append(index)
            return
        if depth >= 2 and not (mid[0]==1 and np.linalg.norm(mid[1:]) < .2):
            result = band(points, mid, -1., 1.)
            if result is not None:
                # A list distinguishes the four-coordinate tests in the file.
                tree.append(result if isinstance(result, list) else [result, result])
                return
        tree.append(-2)
        for bits in product(*[([0,1] if x != y else [0]) for x,y in zip(a,b)]):
            visit(np.where(bits,mid,a), np.where(bits,b,mid), depth+1)

    for j in range(3):
        for sign in ([1,-1] if j == 2 else [1]):
            a, b = np.array([0.,0.,-1.]), np.ones(3)
            a[j] = b[j] = sign
            visit(a,b)

    used = [{}, {}]
    def pack(node, nested=0):
        if isinstance(node, list):
            return [pack(i, 1) for i in node]
        if node < 0:
            return node
        return used[nested].setdefault(node, len(used[nested]))

    tree = [pack(i) for i in tree]
    return dict(s=str(s), dim=DIM, rows=[coarse.rows[i] for i in used[0]],
                more=[fine.rows[i] for i in used[1]], tree=tree)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('s', type=float)
    parser.add_argument('path', type=Path)
    parser.add_argument('--limit', type=int, default=15000)
    args = parser.parse_args()
    if not .667 <= args.s <= .68:
        parser.error('verifier covers 0.667 through 0.68')
    if args.path.exists():
        parser.error('use a fresh path')
    data = search(args.s, args.limit)
    with args.path.open('x') as out:
        json.dump(data, out, separators=(',', ':'))
    verify(args.path)
