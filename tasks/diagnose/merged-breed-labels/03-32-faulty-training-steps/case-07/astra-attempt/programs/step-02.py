# WHY: Compare output-row shifts across hidden-unit weight structure, using only weight statistics and products.
import numpy as np
z=np.load("/work/weights.npz")
F=z["fc2_w"]; A=z["fc1_w"]; b=z["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.sum(axis=1); n=np.linalg.norm(A,axis=1)
print("fc1 row-sum quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles",np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias/row sum/norm correlation",np.corrcoef([b,s,n]))
print("fc2 row correlations\n",np.corrcoef(F))
print("fc2 column-mean quantiles",np.quantile(F.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
for desc, v in [("fc1 row sum",s),("fc1 row norm",n),("fc1 bias",b)]:
    inds=np.argsort(v)
    print(desc, "quartile mean output weights, units 0..11")
    print(np.stack([F[:,i].mean(axis=1) for i in np.array_split(inds,4)],axis=1))
print("per-unit: positive-count, means of 16 smallest / 16 largest weights, correlation with fc1 row sum")
for j in range(12):
    print(j,(F[j]>0).sum(),np.sort(F[j])[:16].mean(),np.sort(F[j])[-16:].mean(),np.corrcoef(F[j],s)[0,1])
print("head matrix product row norms",np.linalg.norm(F@A,axis=1))
print("head matrix product row means",(F@A).mean(axis=1))
