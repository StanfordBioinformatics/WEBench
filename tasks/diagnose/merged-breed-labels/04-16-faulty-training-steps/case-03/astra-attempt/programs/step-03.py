# WHY: Compare class signatures across head-weight geometry, using only weight statistics and products.
import numpy as np
z=np.load("/work/weights_copy.npz")
V=z["fc2_w"]; U=z["fc1_w"]; b=z["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats={
 "fc1_rowsum":U.sum(1),
 "fc1_rownorm":np.linalg.norm(U,axis=1),
 "fc1_bias":b,
 "fc2_colmean":V.mean(0),
 "fc2_colnorm":np.linalg.norm(V,axis=0),
 "fc2_colstd":V.std(0),
 "fc2_colmax":V.max(0),
 "fc2_colmin":V.min(0),
}
print("Stats quantiles")
for k,s in stats.items(): print(k,np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("Class means in low and high halves and quartiles")
for k,s in stats.items():
    order=np.argsort(s)
    print(k)
    for subset in [order[:64],order[64:],order[:32],order[-32:]]:
        print(np.mean(V[:,subset],axis=1))
print("Output cosine similarity")
print((V@V.T)/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
print("Weight-direction products, normalized directions")
for k,s in stats.items():
    t=s-s.mean()
    t/=np.linalg.norm(t)
    print(k,V@t)
print("fc2 row quantiles")
for j in range(12):
    print(j,np.quantile(V[j],np.linspace(0,1,11)))
