# WHY: Decompose a weight-consistency residual into class-weight directions,
# and compare pairwise subspaces using only supplied weight tensors.
import numpy as np
from itertools import combinations
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
Q=S["Q"]; r=S["residual_0.1_0.15"]
qn=np.linalg.norm(Q,axis=1)
print("Q cosines")
print(Q@Q.T/qn[:,None]/qn[None,:])
for key in ["residual_0.01_0.0","residual_0.1_0.15","residual_1.0_0.3"]:
    r=S[key]
    print(key,"r mean/std",r.mean(),r.std())
    for reg in [0.,.1,1.]:
        al=np.linalg.pinv(Q@Q.T+reg*np.eye(12))@Q@r
        print("  ridge",reg,"coefficients",al)
r=S["residual_0.1_0.15"]
# Test how well two suppressive class directions account for the bias residual.
from scipy.optimize import nnls
rows=[]
for i,j in combinations(range(12),2):
    D=-Q[[i,j]].T
    a,err=nnls(D,r)
    rows.append((err,i,j,*a))
print("Best pairs for raw residual",sorted(rows)[:15])
# The channel-independent component is treated as a nuisance, not as a class fault.
one=np.ones(128)/np.sqrt(128)
r0=r-one*(one@r)
Q0=Q-(Q@one)[:,None]*one[None,:]
rows=[]
for i,j in combinations(range(12),2):
    D=-Q0[[i,j]].T
    a,err=nnls(D,r0)
    rows.append((err,i,j,*a))
print("Best pairs with channel-common direction removed",sorted(rows)[:15])
print("class coefficients after channel-common removal",np.linalg.pinv(Q0@Q0.T)@Q0@r0)
# Singular directions of conv5's spatially constant and varying components.
C=W["conv5_w"][:,:,0,:]
U,s,V=np.linalg.svd(C.reshape(128,-1),full_matrices=False)
print("Top conv5 singular directions: sigma, residual cosine, Q alignment")
for k in range(12):
    print(k,round(s[k],4),round(float(U[:,k]@r/np.linalg.norm(r)),4),
          np.round(Q@U[:,k]/qn,3))
