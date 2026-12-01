# WHY: Compare output-weight statistics across hidden-unit weight profiles and inspect weight-only alignments.
import numpy as np
D=np.load("/work/weights.npz")
U=D["fc1_w"]; V=D["fc2_w"]; a=D["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
s=U.mean(axis=1)
print("fc1 row mean quantiles:", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("correlations fc1 row mean vs output col mean, norm:",
      np.corrcoef(s,V.mean(axis=0))[0,1], np.corrcoef(s,np.linalg.norm(V,axis=0))[0,1])
idx=np.argsort(s)
for label,ids in [("lowest32",idx[:32]),("middle64",idx[32:96]),("highest32",idx[96:]),("highest64",idx[64:])]:
    print(label, "row mean:",V[:,ids].mean(axis=1))
    print(label, "row max:",V[:,ids].max(axis=1))
    print(label, "row q90:",np.quantile(V[:,ids],.9,axis=1))
print("head product row norms",np.linalg.norm(V@U,axis=1))
print("output row correlations")
print(np.corrcoef(V))
print("hidden-unit table: index fc1mean bias fc1norm; fc2 weights")
for i in idx:
    print(i,round(s[i],4),round(a[i],4),round(np.linalg.norm(U[i]),4),V[:,i])
