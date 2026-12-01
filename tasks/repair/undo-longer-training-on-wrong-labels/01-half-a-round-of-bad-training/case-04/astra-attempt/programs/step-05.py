# WHY: Inspect robust head-weight distributions and cross-layer geometry to estimate structured drift from weights alone.
import numpy as np
W=np.load("/work/weights.npz")
A,b,B,c=W["fc1_w"],W["fc1_b"],W["fc2_w"],W["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
q=[0,.05,.1,.25,.5,.65,.75,.85,.9,.95,1]
print("B row quantiles",q)
print(np.quantile(B,q,axis=1).T)
print("B row skewness",np.mean((B-B.mean(1,keepdims=True))**3,1)/B.std(1)**3)
print("B positives by row", (B>0).sum(1))
print("row colmean-weighted stats by B class")
for v,name in [(A.std(1),"Astd"),(np.linalg.norm(A,axis=1),"Anorm"),(b,"bias")]:
    v=v-v.mean()
    print(name, B@v/(v@v))
# Head factorization: weight-only linear component and residual.
Bc = B-B.mean(0,keepdims=True)
Q=np.linalg.svd(Bc.T,full_matrices=False)[0][:,:11]
Ap=Q@(Q.T@A)
Ar=A-Ap
print("A/B centered alignment fraction",np.sum(Ap**2)/np.sum(A**2))
print("projected A rowmean std",Ap.mean(1).std(),"residual",Ar.mean(1).std())
print("projection of rowmean onto B for A bias", Q@(Q.T@b))
# Weight covariance summaries by rows, not activations.
print("Amean norm corr per B quantile group:")
for t in [0,.055,.060,.065,.070]:
    mask=A.std(1)>=t
    print(t, mask.sum(), A[mask].mean(), B[:,mask].mean(1),np.quantile(B[:,mask],.8,axis=1))
