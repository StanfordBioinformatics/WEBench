# WHY: build_repair -- Write the chosen analytic, weight-only repair in the required rank-12 factor schema.
import numpy as np
from scipy.optimize import minimize_scalar
from pathlib import Path

A=np.array(W["fc1_w"],dtype=np.float64)
a=np.array(W["fc1_b"],dtype=np.float64)
B=np.array(W["fc2_w"],dtype=np.float64)
b=np.array(W["fc2_b"],dtype=np.float64)
M=np.array(W["mislabel_matrix"],dtype=np.float64)
C=np.array(W["conv6_w"],dtype=np.float64).reshape(128,-1)

mapping=M.argmax(axis=1)
src=np.flatnonzero(mapping!=np.arange(12))
dest=mapping[src]
targets=np.unique(dest)
safe=np.array([j for j in range(12) if j not in set(src) and j not in set(targets)])

# Estimate a shared drift from weight statistics, with shrinkage of uncertain components.
u,s,vt=np.linalg.svd(A,full_matrices=False)
m=A.mean(axis=1)
r=B[targets].mean(axis=0)-B[src].mean(axis=0)
intercept,slope=np.linalg.lstsq(np.c_[np.ones(128),m],r,rcond=None)[0]
rperp=r-(r@u[:,:10])@u[:,:10].T
drift=np.clip(intercept+0.75*slope*m+0.20*(rperp-rperp.mean()),0.0,0.14)

B0=B.copy(); b0=b.copy()
B0[src]+=0.60*drift
B0[targets]-=0.40*drift
b0[src]+=0.06
b0[targets]-=0.04

# A rank-six inverse-coupling direction, using weight products (not feature examples).
Bc=B0-B0.mean(axis=0,keepdims=True)
L=np.tanh((B0[src]-B0[dest]).T/0.10)
R=np.maximum(Bc[src]@A,0.0)
P_safe=B0[safe].T@np.linalg.pinv(B0[safe]@B0[safe].T)@B0[safe]
L=(np.eye(128)-0.50*P_safe)@L
E=L@R
E_norm=np.linalg.norm(E)

# Calibrate only against the frozen convolution's weight Gram matrix.
GC=C@C.T
mask=~np.eye(128,dtype=bool)
def gram_mismatch(Ax):
    G=Ax.T@Ax
    scale=np.sum(G[mask]*GC[mask])/np.sum(GC[mask]**2)
    return np.linalg.norm((G-scale*GC)[mask])/np.linalg.norm(G[mask])

opt=minimize_scalar(lambda t:gram_mismatch(A+t*E/E_norm),
                    bounds=(0.0,3.0),method="bounded")
step=0.75*float(opt.x)/E_norm
delta_A=step*E
delta_a=step*(L@R.mean(axis=1))
A0=A+delta_A

# A small, shrunken adjustment to source contrast, again based only on weight Grams.
cu,cs,_=np.linalg.svd(C,full_matrices=False)
As=A0@cu[:,:10]
G=As@As.T
H=np.eye(12)-np.ones((12,12))/12.0
base=B0[safe].mean(axis=0)
base_b=b0[safe].mean()
def contrast_score(scale):
    T=B0.copy()
    T[src]=base+scale*(T[src]-base)
    F=T.T@H@T
    return np.sum(F[mask]*G[mask])/np.sqrt(np.sum(F[mask]**2)*np.sum(G[mask]**2))

opt_contrast=minimize_scalar(lambda x:-contrast_score(x),
                            bounds=(0.7,1.4),method="bounded")
contrast=1.0+0.5*np.clip(float(opt_contrast.x)-1.0,0.0,0.20)
Bfinal=B0.copy(); bfinal=b0.copy()
Bfinal[src]=base+contrast*(B0[src]-base)
bfinal[src]=base_b+contrast*(b0[src]-base_b)

# Pad the six first-layer factors to the required twelve columns/rows.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:len(src)]=step*L
V1[:len(src),:128]=R
V1[:len(src),128]=R.mean(axis=1)
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack((Bfinal-B,bfinal-b)).astype(np.float64)

out={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for key,x in out.items():
    assert x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
assert np.allclose(U1@V1,np.column_stack((delta_A,delta_a)),atol=1e-14)
np.savez("/work/answer.npz",**out)

print("build_repair")
print("source / target / unaffected indices:",src,targets,safe)
print("drift intercept and slope:",intercept,slope)
print("fc1 weight-Gram mismatch before / after:",gram_mismatch(A),gram_mismatch(A0))
print("fc1 edit norm / rank:",np.linalg.norm(U1@V1),np.linalg.matrix_rank(U1@V1))
print("fc2 edit norm / rank:",np.linalg.norm(V2),np.linalg.matrix_rank(V2))
print("source contrast factor:",contrast)
print("unaffected fc2 weight/bias entries unchanged:",
      np.array_equal(Bfinal[safe],B[safe]) and np.array_equal(bfinal[safe],b[safe]))
for key,x in out.items():
    print(key,x.shape,x.dtype,"max absolute entry",np.max(np.abs(x)))
print("saved",Path("/work/answer.npz").stat().st_size,"bytes")
