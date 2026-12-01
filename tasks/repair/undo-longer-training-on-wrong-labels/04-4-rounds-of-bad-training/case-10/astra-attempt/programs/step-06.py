# WHY: Construct and inspect a pooled, weight-only drift correction and within-group contrast geometry.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
D=np.vstack([B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)])
X=np.column_stack([np.ones(128),A.sum(1)])
coef=np.linalg.lstsq(X,D.mean(0),rcond=None)[0]
q=X@coef
res=D-q
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("pooled drift intercept/slope",coef)
print("residual correlation",np.corrcoef(res))
print("residual group means/std",res.mean(1),res.std(1))
print("drift quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
C=B.copy(); C[[1,9]]-=q
cc=c.copy(); cc[[1,9]]-=.08
K=B[[1,9,2,3,8,10]]
K=K-K.mean(0)
Q=np.linalg.svd(K,full_matrices=False)[2][:5].T
for group in [[0,1,4,7],[5,6,9,11]]:
    T=C[group]-C[group].mean(0)
    TA=T@A
    print("group",group)
    print("centered row norms",np.linalg.norm(T,axis=1))
    print("centered effective-linear row norms",np.linalg.norm(TA,axis=1))
    print("centered row Gram\n",T@T.T)
    print("effective-linear Gram\n",TA@TA.T)
    print("fraction squared norm in coarse span",np.sum((T@Q)**2,axis=1)/np.sum(T**2,axis=1))
    print("inner products with coarse rows\n",T@K.T)
    print("biases centered",cc[group]-cc[group].mean())
U,s,Vh=np.linalg.svd(A,full_matrices=False)
T=np.vstack([C[g]-C[g].mean(0) for g in [[0,1,4,7],[5,6,9,11]]])
print("internal contrast energy by fc1 left singular direction",np.sum((T@U[:,:20])**2,axis=0))
print("squared singulars",s[:20]**2)
np.savez("/work/drift_analysis.npz",q=q,coef=coef,C=C,cc=cc,res=res)
