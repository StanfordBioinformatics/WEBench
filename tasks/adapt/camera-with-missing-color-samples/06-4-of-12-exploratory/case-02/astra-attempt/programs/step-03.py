# WHY: Analyze observable filter energy using only camera matrices, source weights,
# and the weight-derived covariance; no network is run.
import numpy as np
Z=np.load("/work/source_weights.npz")
M=np.load("/work/local_metrics.npz")
B=M["B"]
Sm=B@M["relative"]@B.T
for m in range(4):
    ids=np.arange(3)*4+m
    C=Sm[np.ix_(ids,ids)]
    e,U=np.linalg.eigh(C)
    Sm[np.ix_(ids,ids)]=(U*np.maximum(e,1e-6))@U.T
S=B.T@Sm@B
A=np.zeros((4,12))
R=Z["cam_resp"][:,:,0,:].reshape(4,3)
for s in range(4):
    A[s,np.arange(3)*4+s]=R[s]
T=S@A.T@np.linalg.inv(A@S@A.T)
E=S-T@A@S
F=Z["conv1_w"].reshape(96,12)
base=np.einsum("oi,ij,oj->o",F,S,F)
err=np.einsum("oi,ij,oj->o",F,E,F)
ret=1-err/base
print("Retained filter variance:",np.percentile(ret,[0,10,25,50,75,90,100]))
print("Total BN-normalized retained fraction:",ret.mean())
print("Cell RGB mean reconstruction map:\n",T.reshape(3,4,4).mean(axis=1))
print("Mean RGB conditional error covariance:\n",
      E.reshape(3,4,3,4).mean(axis=(1,3)))
print("Mean RGB original covariance:\n",
      S.reshape(3,4,3,4).mean(axis=(1,3)))
print("Lowest-retention filters:")
for j in np.argsort(ret)[:16]:
    print(j,"retention",round(ret[j],4),
          "gamma",Z["bn1_g"][j],"beta",Z["bn1_b"][j],
          "weights",np.round(Z["conv1_w"][j],3))
np.savez("/work/projection.npz",covariance=S,camera=A,projection=T,
         residual_covariance=E,retention=ret,mu=M["mu"])
