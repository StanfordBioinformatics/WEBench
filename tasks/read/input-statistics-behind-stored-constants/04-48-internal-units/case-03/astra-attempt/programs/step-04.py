# WHY: Build analytic Gaussian covariance equations and their Jacobian using only stored weights and moments.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

D = np.load("/work/source_arrays.npz")
C = np.load("/work/cov_linear.npz")
B, N, S0 = C["B"], C["N"], C["S0"]
SB = np.einsum("ak,aij->kij", N, B)
A = D["W1"]/np.sqrt(D["v1"])[:,None]
g, b = D["g1"], D["be1"]
a = b/g
phi = np.exp(-a*a/2)/np.sqrt(2*np.pi)
F = ndtr(a)
hm = g*(phi+a*F)
hv = g*g*((1+a*a)*F+a*phi)-hm*hm
ii,jj = np.triu_indices(len(g),1)
R0 = (A@S0@A.T)[ii,jj]
T = np.einsum("pa,kab,pb->pk", A[ii], SB, A[jj])
fixed = np.linalg.norm(T,axis=1)<1e-12
singular = fixed & (np.abs(R0)>1-1e-12)
variable = ~singular
Q = 2*D["W2"][:,ii]*D["W2"][:,jj]
base = (D["W2"]**2)@hv
scale = np.maximum(D["v2"],0.02)

def sigma(u):
    return S0 + np.einsum("k,kij->ij",u,SB)

def covpairs(r, nodes=80):
    # Plackett: d Phi_2(a,b;r)/dr = phi_2(a,b;r).
    # Price: d Cov(ReLU(g_i Z_i+b_i),ReLU(g_j Z_j+b_j))/dr
    #        = g_i*g_j*Phi_2(a_i,a_j;r).
    # Transform the correlation integral with r=sin(theta).
    cov = np.empty_like(r)
    prob = np.empty_like(r)
    ids = np.flatnonzero(variable)
    rr = r[ids]
    if np.max(np.abs(rr)) >= 1:
        raise ValueError("Invalid nonsingular correlation")
    aa, bb = a[ii[ids]],a[jj[ids]]
    x,w = leggauss(nodes)
    theta = np.arcsin(rr)
    t = theta[:,None]*(x[None,:]+1)/2
    st, ct = np.sin(t),np.cos(t)
    dens = np.exp(-(aa[:,None]**2+bb[:,None]**2
                   -2*aa[:,None]*bb[:,None]*st)/(2*ct**2))/(2*np.pi)
    wt = theta[:,None]*w[None,:]/2
    p0 = F[ii[ids]]*F[jj[ids]]
    prob[ids] = p0+np.sum(wt*dens,axis=1)
    cov[ids] = g[ii[ids]]*g[jj[ids]]*(
        rr*p0+np.sum(wt*(rr[:,None]-st)*dens,axis=1))
    for k in np.flatnonzero(singular):
        i,j = ii[k],jj[k]
        ai,aj = a[i],a[j]
        if R0[k] > 0:
            low, high = min(ai,aj),max(ai,aj)
            E = (1+ai*aj)*ndtr(low)+high*np.exp(-low*low/2)/np.sqrt(2*np.pi)
            prob[k] = ndtr(low)
        elif ai+aj>0:
            pp = ndtr(ai)+ndtr(aj)-1
            E = (ai*aj-1)*pp+aj*phi[i]+ai*phi[j]
            prob[k] = pp
        else:
            E, prob[k] = 0.0,0.0
        cov[k] = g[i]*g[j]*E-hm[i]*hm[j]
    return cov,prob

def equations(u,nodes=80,jac=True):
    r = R0+T@u
    cp,pr = covpairs(r,nodes)
    pred = base+Q@cp
    residual = (pred-D["v2"])/scale
    if not jac:
        return residual,pred
    J = ((Q*(g[ii]*g[jj]*pr)[None,:])@T)/scale[:,None]
    return residual,J,pred
'''
Path("/work/moments.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import moments as M
u = np.zeros(M.N.shape[1])
r,J,pred = M.equations(u)
r160,_,pred160 = M.equations(u,nodes=160)
print("Exactly correlated pairs:", np.sum(M.singular))
print("Other fixed pairs:", np.sum(M.fixed & ~M.singular))
print("Nonzero W1/W2 entries:",np.count_nonzero(M.D["W1"]),np.count_nonzero(M.D["W2"]))
print("Initial max relative moment residual:",np.max(np.abs(r)))
print("Initial residual norm:",np.linalg.norm(r))
print("80 vs 160 node max variance difference:",np.max(np.abs(pred-pred160)))
sj = np.linalg.svd(J,compute_uv=False)
print("Jacobian rank:",np.linalg.matrix_rank(J),"extreme singular values:",sj[[0,-1]])
# Deterministic covariance-space derivative check, not an input/network evaluation.
direction = np.arange(1,len(u)+1,dtype=float)
direction /= np.linalg.norm(direction)
eps = 1e-6
rp,_ = M.equations(u+eps*direction,jac=False)
rm,_ = M.equations(u-eps*direction,jac=False)
print("Jacobian directional max error:",np.max(np.abs((rp-rm)/(2*eps)-J@direction)))
