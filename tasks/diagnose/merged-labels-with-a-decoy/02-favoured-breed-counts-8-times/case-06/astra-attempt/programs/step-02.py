# WHY: Analyze head-weight geometry and column distributions; these are weight-only products and summaries.
import numpy as np
W=np.load("/work/weights.npz")
V=W["fc2_w"]; F=W["fc1_w"]; b=W["fc2_b"]; d=W["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=F.sum(1); norms=np.linalg.norm(F,axis=1)
print("Hidden-row summaries: index fc1_sum fc1_norm fc1_bias fc2_min fc2_max fc2_mean")
for j in np.argsort(s):
    print(j, *np.round([s[j],norms[j],d[j],V[:,j].min(),V[:,j].max(),V[:,j].mean()],4))
for maskname,mask in [("sum<0",s<0),("sum>0",s>0),("sum>1",s>1),("sum>2",s>2),("norm>.7",norms>.7),("norm<.6",norms<.6)]:
    print(maskname,"n",mask.sum())
    print("mean",V[:,mask].mean(1))
    print("std",V[:,mask].std(1))
    print("min",V[:,mask].min(1),"max",V[:,mask].max(1))
print("fc2 quantiles rows:\n",np.quantile(V,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("V times fc1 row sum:",V@s)
print("V times fc1 bias:",V@d)
P=V@F
print("V@F norms",np.linalg.norm(P,axis=1))
print("V@F cosines:\n",P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
print("F row singular values:",np.linalg.svd(F,compute_uv=False)[:25])
print("V singular values:",np.linalg.svd(V,compute_uv=False))
