"""Replay a direction cover using rational intervals and positive pivots only."""
from fractions import Fraction as F
from itertools import product
from math import factorial, lcm
from pathlib import Path
import json
import sys
from check_projection import normal

def require(ok):
    if not ok:
        raise ArithmeticError("invalid matrix certificate")

def inverse(A):
    # Symmetric positive definite iff all elimination pivots are positive.
    n = len(A)
    scale = lcm(*(x.denominator for row in A for x in row))
    W = [[int(scale*x) for x in row]+[int(i == j) for j in range(n)]
         for i,row in enumerate(A)]
    # Fraction-free Gauss-Jordan. The pivot is the leading principal
    # minor of the scaled input. Check every division for exactness.
    previous = 1
    for j in range(n):
        pivot = W[j][j]
        require(pivot > 0)
        for i in range(n):
            if i == j:
                continue
            a = W[i][j]
            for k in range(2*n):
                numerator = pivot*W[i][k]-a*W[j][k]
                W[i][k], remainder = divmod(numerator, previous)
                require(remainder == 0)
        previous = pivot
    return [[F(scale*x,previous) for x in row[n:]] for row in W]


def mats(dim):
    # Integrate products He_i He_j under the Gaussian on quarter intervals.
    edges = []
    for k in range(-20,21):
        x = F(k,4)
        p,P,t,T = normal(abs(x))
        edges.append((x,p,P,t,T) if k>=0 else (x,p,P,1-T,1-t))
    ans = []
    for (x,p,P,t,T),(y,u,U,v,V) in zip(edges,edges[1:]):
        high, low = [T-v], [t-V]
        for n in range(1,2*dim-1):
            a,b = x**(n-1), -y**(n-1)
            low.append(min(a*p,a*P)+min(b*u,b*U)+(n-1)*low[n-2])
            high.append(max(a*p,a*P)+max(b*u,b*U)+(n-1)*high[n-2])
        H = [[1],[0,1],[-1,0,1],[0,-3,0,1]]
        while len(H) < dim:
            n = len(H)-1
            poly = [0]+H[-1]
            for i,c in enumerate(H[-2]):
                poly[i] -= n*c
            H.append(poly)
        table = []
        for left,right in product(H,repeat=2):
            sums = [(a*b, i+j) for i,a in enumerate(left) for j,b in enumerate(right) if a*b]
            table.append((sum(min(c*low[k],c*high[k]) for c,k in sums),
                          sum(max(c*low[k],c*high[k]) for c,k in sums)))
        ans.append(table)
    # Pack interval endpoints at a shared scale for integer dot products.
    den = 10**22
    return [[(lo*den//1, -(-hi*den//1)) for lo,hi in line] for line in zip(*ans)]

def matrix(row, s, moments, dim, rank):
    unit = 10**22
    g,*z = [F(n,10**8) for n in row]
    r = F(9,10)
    require(len(z)==40 and 0<g<=s/10 and min(z)>=s-r)
    require(sum(max(a*x,a*y) for a,(x,y) in zip(z,moments[0]))<=g*unit)
    e = r-s+(dim+1)*(s-r**(dim+1)-s/10)
    require(e>0 and min(z)>-e and s-s/10 > r**(dim+1)*((dim+2)*r-(dim+1)))
    weight = [(-a*unit/(a+e))//1 for a in z]
    # Bound I + integral of -z/(e+z) He_i He_j, with factorial diagonal.
    M = [[F(factorial(i)*(i==j)) for j in range(dim)] for i in range(dim)]
    den = 10**13
    for i in range(dim):
        for j in range(i+1):
            pairs = moments[dim*i+j]
            low = high = 0
            for a,(x,y) in zip(weight,pairs):
                low += a*(x if a>=0 else y) + min(0,x)
                high += a*(y if a>=0 else x) + max(0,y)
            low,high = F(low,unit**2), F(high,unit**2)
            bound = F(-(-high*den//1),den)
            M[i][j] += bound
            if i != j:
                M[j][i] += bound
                # Diagonal dominance makes M an upper bound in PSD order.
                pad = F(-((low-bound)*den//1),den)
                M[i][i] += pad
                M[j][j] += pad
    K = [[e*a for a in row] for row in inverse(M)]
    for j in range(dim):
        k = j+1
        K[j][j] += (r-s+k*(s-r**k)-e-(k*g if j>=rank else 0))/factorial(j)
    inv = inverse(K)
    return [[F(factorial(i)*(i==j),i+1)-g*inv[i][j] for j in range(rank)] for i in range(rank)]

def near_axis(s, legacy):
    # Verify the coefficient and tail bounds used outside the matrix cover.
    r = F(9,10)
    m = s/10
    require(r+2*s-3*r**3 > 0 and 2*r*r-r-s <= F('.8')*m)
    require((r-s)/4+s-r**4 >= m and r**4*(5*r-4) < s-m)

    delta = F(7, 6*(128 if legacy else 256)**2)
    require(delta < F('.0085' if legacy else '.00425')**2)
    width, multiple = (F('.0085'),4) if legacy else (F('.00425'),6)
    eta = F('.7') if legacy else F('.8')
    require(2*r*r-r-s <= eta*m)
    eigen = 1-eta*delta/(1-eta)
    require(eigen > F('.99') and eigen*(1-delta) > F('.9')**2)
    require(1/(1-eta)/F('1.9') < multiple/2)
    _, p, _, t = normal(F(5))
    require(2*(5*p+t)<F('.00002') and 2*(130*p+2*t)<F('.0004'))
    require((F('.10')-F(5,2)*multiple*width)**2 > multiple*F('.00002'))
    require((F('.45')-12*multiple*width)**2 > multiple*F('.0004'))
    require(2*F('.10')**2+F('1.5')*F('.45')**2 < eigen)


def verify(path):
    text = json.loads(Path(path).read_text())
    s = F(text['s'])
    dim = text.get('dim', 4)
    require(dim in (4, 8) and F('.667')<=s<=F('.68'))
    if dim==4:
        require(s>=F('.675'))
    near_axis(s,dim==4)
    moments = mats(dim)
    matrices = [matrix(row,s,moments,dim,3) for row in text['rows']]
    more = [matrix(row,s,moments,dim,4) for row in text.get('more',[])]
    nodes = iter(text['tree'])
    leaves = [0,0]
    def test(R,box):
        den = lcm(*(a.denominator for row in R for a in row))
        ints = [[int(x*den) for x in row] for row in R]
        base = lcm(*(x.denominator for ab in box for x in ab))
        points = list(product(*[set(int(x*base) for x in ab) for ab in box]))
        for v in points:
            rv = [sum(x*y for x,y in zip(row,v)) for row in ints]
            for w in points:
                require(sum(x*y for x,y in zip(w,rv))>0)
        leaves[0]+=1
    def band(node,box,x,y):
        if isinstance(node,list):
            require(len(node)==2)
            band(node[0],box,x,(x+y)/2)
            band(node[1],box,(x+y)/2,y)
        else:
            require(0<=node<len(more))
            test(more[node],list(box)+[(x,y)])
    def visit(box):
        k = next(nodes)
        if isinstance(k,list):
            band(k,box,F(-1),F(1))
        elif k==-2:
            def split(a,b):
                return [(a,b)] if a==b else [(a,(a+b)/2),((a+b)/2,b)]
            for sub in product(*(split(*ab) for ab in box)):
                visit(sub)
        elif k==-1:
            require(box[0]==(1,1) and max(abs(x) for ab in box[1:] for x in ab)<=F(1,128 if dim==4 else 256))
            leaves[1]+=1
        else:
            require(0<=k<len(matrices))
            test(matrices[k],box)
    for j in range(3):
        for sign in ([1,-1] if j==2 else [1]):
            box=[(F(0),F(1)),(F(0),F(1)),(F(-1),F(1))]
            box[j]=(F(sign),F(sign))
            visit(box)
    require(next(nodes,'end')=='end')
    print('s =',s,'positive matrices:',len(matrices)+len(more),'boxes:',leaves[0],'near-axis boxes:',leaves[1])

if __name__ == '__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results/matrix.json')
