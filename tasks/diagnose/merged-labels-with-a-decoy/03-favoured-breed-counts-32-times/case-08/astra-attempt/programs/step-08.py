# WHY: Measure positive-path and linear weight products between head tensors; no activations are computed.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
for name,a in [("raw",v),("row-centered",v-v.mean(1,keepdims=True)),
               ("positive",np.maximum(v,0)),
               ("top-quarter",np.where(v>=np.quantile(v,.75,axis=1)[:,None],v,0))]:
    p=a@f
    print("\n",name,": product row mean, norm, centered norm; supporting fc1 mean")
    for j in range(12):
        supp=(a[j]@f.mean(1))/(np.sum(np.abs(a[j]))+1e-12)
        print(j,np.round([p[j].mean(),np.linalg.norm(p[j]),
                         np.linalg.norm(p[j]-p[j].mean()),supp],5))
print("\nMaximum pairwise row contrasts on nonnegative L1-normalized hidden directions:")
margin=np.empty((12,12))
for j in range(12):
    for k in range(12):
        margin[j,k]=np.max(v[j]-v[k])
print(np.round(margin,4))
