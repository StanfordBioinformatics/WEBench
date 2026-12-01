
import numpy as np
from scipy.optimize._numdiff import approx_derivative
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
planes = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
nu = n-1
lim = 4*np.pi/9
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
def amap(q):
    A = np.zeros((12,12))
    for b,inds in enumerate(planes):
        t,g = q[b],np.exp(q[6+b])
        A[np.ix_(inds,inds)] = g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A
def objective(q, grad=True):
    A = amap(q)
    V = A @ C @ A.T
    iv = np.linalg.inv(V)
    sign, ld = np.linalg.slogdet(V)
    f = .5*nu*(ld+np.trace(iv@S))
    if not grad:
        return f
    G = .5*nu*(iv-iv@S@iv)
    J = np.array([[0.,-1.],[1.,0.]])
    dg = np.empty(12)
    for b, inds in enumerate(planes):
        E = np.zeros((12,12))
        E[np.ix_(inds,inds)] = J
        dV = E@V + V@E.T
        dg[b] = np.sum(G*dV)
        E[np.ix_(inds,inds)] = np.eye(2)
        dV = E@V + V@E.T
        dg[6+b] = np.sum(G*dV)
    return f,dg
def hessian(q):
    H = approx_derivative(lambda a:objective(a)[1],q,method="3-point")
    return (H+H.T)/2
