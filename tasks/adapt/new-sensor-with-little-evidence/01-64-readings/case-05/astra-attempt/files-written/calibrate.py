
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, m, S, n = M["C"], M["m"], M["S"], int(M["n"])
mu = D["mu"]
pairs = D["planes"].astype(int)
Ci = np.linalg.inv(C)
limit = 4*np.pi/9
bounds = [(-limit,limit)]*6 + [(-.4,.4)]*6 + [(-1.5,1.5)]*12
J = np.array([[0.,-1.],[1.,0.]])

def matrices(p):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b, ij in enumerate(pairs):
        t, l = p[b], p[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)] = np.exp(l)*R
        B[np.ix_(ij,ij)] = np.exp(-l)*R.T
    return A, B

def objective(p, gradient=True):
    A,B = matrices(p)
    beta = p[12:]
    r = B@(m-beta)-mu
    T = B@S@B.T
    f = n*(2*p[6:12].sum() + .5*(np.sum(Ci*T.T)+r@Ci@r))
    if not gradient:
        return f
    H = n*(Ci@B@S + np.outer(Ci@r, m-beta))
    g = np.empty(24)
    for b,ij in enumerate(pairs):
        Bij = B[np.ix_(ij,ij)]
        Hij = H[np.ix_(ij,ij)]
        g[b] = np.sum(Hij*(-Bij@J))
        g[6+b] = 2*n - np.sum(Hij*Bij)
    g[12:] = -n*B.T@Ci@r
    return f,g

def initial():
    p = np.zeros(24)
    for b, ij in enumerate(pairs):
        cb = C[np.ix_(ij,ij)]
        sb = S[np.ix_(ij,ij)]
        vc,ec = np.linalg.eigh(cb)
        vs,es = np.linalg.eigh(sb)
        tc = np.arctan2(ec[1,-1],ec[0,-1])
        ts = np.arctan2(es[1,-1],es[0,-1])
        t = (ts-tc+np.pi/2)%np.pi-np.pi/2
        p[b] = np.clip(t,-limit,limit)
        c,s = np.cos(p[b]),np.sin(p[b])
        R = np.array([[c,-s],[s,c]])
        p[6+b] = np.clip(.5*np.log(.5*np.trace(np.linalg.solve(cb,R.T@sb@R))),-.4,.4)
    A,B = matrices(p)
    p[12:] = np.clip(m-A@mu,-1.5,1.5)
    return p
