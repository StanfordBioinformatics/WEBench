# WHY: Minimize a weight-matrix objective at rank 20 while preserving each column's metric norm.
# This optimization has no inputs, labels, network outputs, or activation targets.
import numpy as np
from scipy.linalg import svd
w=np.load('/work/source_weights.npz')
m=np.load('/work/compression_metric.npz')
Z=m['Z']; R=m['R']; v=m['v']; sd=np.sqrt(v)
g=w['l0_ln2_g']; anchor=m['anchor']
vals,V=np.linalg.eigh((Z@R@Z.T+Z@R.T@Z.T)/2)
U=V[:,np.argsort(vals)[::-1][:20]]
B=U.T@Z
B*=sd[None,:]/np.linalg.norm(B,axis=0)[None,:]
ZR=Z@R
total=np.sum(ZR*Z)
rdiag=np.diag(R)
def objective(U,B):
    D=Z-U@B
    return np.sum((D@R)*D)/total
print('normalized-column initialization objective',objective(U,B))
history=[]
for outer in range(160):
    left,_,right=svd(ZR@B.T,full_matrices=False)
    U=left@right
    S=U.T@ZR
    BR=B@R
    for sweep in range(4):
        order=range(512) if (outer+sweep)%2==0 else range(511,-1,-1)
        for j in order:
            direction=S[:,j]-BR[:,j]+B[:,j]*rdiag[j]
            norm=np.linalg.norm(direction)
            if norm<1e-18: continue
            bj=direction*(sd[j]/norm)
            delta=bj-B[:,j]
            B[:,j]=bj
            BR+=delta[:,None]*R[j:j+1,:]
    loss=objective(U,B)
    history.append(loss)
    if outer%20==0 or outer==159:
        print('iteration',outer,'relative weight objective',loss)
    if outer>20 and abs(history[-1]-history[-11])<1e-10:
        break
A=(m['iroot']@U)/g[:,None]
b=w['l0_mlp_in_b']+anchor@(w['l0_mlp_in_w']-A@B)
np.savez('/work/norm_preserving_candidate.npz',A=A.astype(np.float64),
         B=B.astype(np.float64),b_in=b.astype(np.float64))
np.savez('/work/norm_optimization.npz',U=U,B=B,history=history)
print('metric column norm relative error',np.max(np.abs(np.sum(B*B,axis=0)/v-1)))
print('rank',np.linalg.matrix_rank(A@B))
print('bias percentiles',np.percentile(b,[0,25,50,75,100]))
