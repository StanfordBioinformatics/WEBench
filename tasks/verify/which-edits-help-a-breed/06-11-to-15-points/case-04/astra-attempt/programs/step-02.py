# WHY: Compare edit directions with head weights and feature constraints using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
V=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 norms",np.linalg.norm(A,axis=1))
print("fc1 biases",b)
print("fc1 positive counts",np.sum(A>0,axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[::8])
print("edit row cosine matrix")
print((V@V.T)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:]))
print("edit per-feature RMS",np.sqrt(np.mean(V**2,axis=0)))
for j,c in enumerate(cs):
    d=V[j]
    inds=np.argsort(np.abs(d))[-12:][::-1]
    print("\nedit",j,"sum",d.sum(),"dot fc1 bias",d@b,"max coeff features",inds)
    print("coefficients",d[inds])
    print("A norms",np.linalg.norm(A[inds],axis=1),"A biases",b[inds])
    corr=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
    print("fc2 cosines",corr)
    a=np.linalg.lstsq(F.T,d,rcond=None)[0]
    print("projection residual fraction",np.linalg.norm(d-a@F)/np.linalg.norm(d),"projection coefficients",a)
print("always dead from nonnegative g",np.flatnonzero(np.all(A<=0,axis=1)&(b<=0)))
