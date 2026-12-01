# WHY: Construct weight-only output corrections and gauge-invariant rollback directions; calibrate their size against frozen-layer Gram alignment.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
src=np.array([0,4,5,6,8,11]); tgt=np.array([9,3,9,9,3,3]); targets=np.array([3,9])
u,s,v=np.linalg.svd(A,full_matrices=False)
m=A.mean(1)
r=B[targets].mean(0)-B[src].mean(0)
coef=np.linalg.lstsq(np.c_[np.ones(128),m],r,rcond=None)[0]
rp=r@(np.eye(128)-u[:,:10]@u[:,:10].T)
# Shrink the slope and the noisy residual; retain the observed common offset.
p=np.clip(coef[0]+.75*coef[1]*m+.20*(rp-rp.mean()),0,.14)
B0=B.copy(); B0[src]+=.60*p; B0[targets]-=.40*p
c0=c.copy(); c0[src]+=.06; c0[targets]-=.04
Bc=B0-B0.mean(0)
D=(B0[src]-B0[tgt]).T
Q=Bc[src]@A
GC=C@C.T; mask=~np.eye(128,dtype=bool)
def objective(Ax):
    G=Ax.T@Ax
    scale=np.sum(G[mask]*GC[mask])/np.sum(GC[mask]**2)
    return np.linalg.norm((G-scale*GC)[mask])/np.linalg.norm(G[mask])
print("offset fit",coef,"drift percentiles",np.percentile(p,[0,10,25,50,75,90,100]))
print("B0 means",B0.mean(1),"B0 std",B0.std(1))
print("centered class weight-product means/std",Q.mean(1),Q.std(1))
results={}
for lname,L in [("linear",D),("softsign",np.tanh(D/.10))]:
    for rname,R in [("signed",Q),("positive",np.maximum(Q,0)),("positive_floor",np.maximum(Q,0)+.03)]:
        E=L@R
        norm=np.linalg.norm(E)
        opt=minimize_scalar(lambda t:objective(A+t*E/norm),bounds=(0,3),method="bounded")
        key=lname+"_"+rname
        results[key]=(opt.x,float(opt.fun))
        print(key,"raw norm",norm,"best norm",opt.x,"objective",opt.fun,
              "delta mean/std", (opt.x*E/norm).mean(),(opt.x*E/norm).mean(1).std())
        if key=="softsign_positive":
            np.savez("/work/provisional_design.npz", B0=B0,c0=c0,drift=p,L=L,R=R,
                     optimal_norm=opt.x,raw_norm=norm)
print("baseline objective",objective(A))
