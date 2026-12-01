# WHY: Examine head sign structure and its relation to fc1 parameters to assess analytic merging rules.
import numpy as np
z=np.load("/work/source_head.npz")
A=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]; fb=z["fc1_b"]; pairs=z["pairs"]
C=A-A.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("head quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("centered head quantiles",np.quantile(C,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("row sums",C.sum(1))
print("fc1 row sum range",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm range",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("head column norms",np.quantile(np.linalg.norm(C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1/head feature norm correlation",np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
print("largest head features: idx; fc1 norm,sum,bias; 20 centered output coefficients")
for j in np.argsort(np.linalg.norm(C,axis=0))[-16:]:
    print(j,np.linalg.norm(F[j]),F[j].sum(),fb[j],np.round(C[:,j],3))
M=C[pairs].mean(1)
D=(C[pairs[:,0]]-C[pairs[:,1]])/2
print("pair-mean Gram:",M@M.T)
print("pair-difference Gram:",D@D.T)
print("mean-difference overlap norms",np.linalg.norm(M@D.T,axis=1))
print("mean biases",b[pairs].mean(1))
print("mean and max total centered coefficients per target:")
print(np.stack([M.sum(1), C[pairs].max(1).sum(1)],axis=1))
print("fc1 singular values",np.linalg.svd(F,compute_uv=False)[:24])
