# WHY: Identify possible pre-existing inactive units from bounded, initialization-scale outgoing weights; no activations are computed.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
a=np.asarray(W["fc1_b"])
M=np.asarray(W["mislabel_matrix"]); N=np.flatnonzero(M.sum(1)); R=np.flatnonzero(M.sum(0))
bound=1/np.sqrt(128)
ix=np.flatnonzero(np.max(np.abs(B),axis=0)<=bound)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("initial bound",bound,"candidate count",len(ix),"indices",ix)
print("index, Amean, Arange, Acenterednorm, bias, Bmin, Bmax, Bnorm, Nmean, Rmean")
for j in ix:
    print(j,A[j].mean(),np.ptp(A[j]),np.linalg.norm(A[j]-A[j].mean()),a[j],
          B[:,j].min(),B[:,j].max(),np.linalg.norm(B[:,j]),B[N,j].mean(),B[R,j].mean())
print("A and B distributions for three lowest-range units")
for j in np.argsort(np.ptp(A,axis=1))[:3]:
    print(j, "A quantiles",np.quantile(A[j],[0,.05,.25,.5,.75,.95,1]),"B",B[:,j])
