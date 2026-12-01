
import numpy as np
D = np.load("/work/source.npz")
T = np.load("/work/stats.npz")
C,S,m = T["C"],T["S"],T["m"]
P,mu = D["P"],D["mu"]
L = np.linalg.inv(P)
Ci = np.linalg.inv(C)
pairs = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
lim = 4*np.pi/9
E = np.zeros((12,12,12))
for b,(i,j) in enumerate(pairs):
    E[2*b,i,i] = E[2*b,j,j] = 1.
    E[2*b+1,i,j] = 1.
    E[2*b+1,j,i] = -1.
K = np.einsum("ij,ajk,bik->ab",Ci,E@S,E)
K = (K+K.T)/2
def coeff(t):
    t = np.asarray(t)
    v = np.empty(t.shape)
    v[...,0::2] = np.exp(-t[...,6:])*np.cos(t[...,:6])
    v[...,1::2] = np.exp(-t[...,6:])*np.sin(t[...,:6])
    return v
def value(t):
    v = coeff(t)
    return 2*(n-1)*np.sum(t[...,6:],axis=-1) + n/2*np.sum((v@K)*v,axis=-1)
def derivatives(t):
    v = coeff(t)
    kv = K@v
    J = np.zeros((12,12))
    for b in range(6):
        J[2*b:2*b+2,b] = [-v[2*b+1],v[2*b]]
        J[2*b:2*b+2,6+b] = -v[2*b:2*b+2]
    grad = n*J.T@kv
    grad[6:] += 2*(n-1)
    H = n*J.T@K@J
    for b in range(6):
        ix = slice(2*b,2*b+2)
        H[b,b] -= n*(v[ix]@kv[ix])
        H[6+b,6+b] += n*(v[ix]@kv[ix])
        cross = -n*(J[ix,b]@kv[ix])
        H[b,6+b] += cross
        H[6+b,b] += cross
    return grad,H
def AB(t):
    B = np.einsum("a,aij->ij",coeff(t),E)
    return np.linalg.inv(B),B
