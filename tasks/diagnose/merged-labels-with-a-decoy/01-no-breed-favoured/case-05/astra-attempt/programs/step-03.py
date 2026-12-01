# WHY: Compare output-weight patterns and their relationships to fc1 parameters, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); H=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
s=H.mean(axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row correlations")
print(np.corrcoef(F))
print("fc1 row-mean quintile boundaries",np.quantile(s,np.arange(6)/5))
order=np.argsort(s)
for part in np.array_split(order,5):
    print("n",len(part),"mean fc1 row mean",s[part].mean(),"fc2 row means",F[:,part].mean(axis=1))
print("Per-output: corr(fc2 row, fc1 row mean), corr with fc1 bias, upper16 mean, lower16 mean")
for j in range(12):
    so=np.sort(F[j])
    print(j,np.corrcoef(F[j],s)[0,1],np.corrcoef(F[j],b)[0,1],so[-16:].mean(),so[:16].mean())
print("fc2 row means, after centering each column")
print((F-F.mean(axis=0)).mean(axis=1))
print("fc2 singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(H,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column norms quantiles",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("Per class top 12 output weights and fc1 row means on their columns:")
for j in range(12):
    ids=np.argsort(F[j])[-12:]
    print(j,ids, F[j,ids],s[ids])
