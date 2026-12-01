# WHY: Measure only tensor geometry, including feature selectivity and alignment of the two head matrices.
import numpy as np
D=np.load("/work/weights_head.npz")
V=D["fc2_w"]; F=D["fc1_w"]; b=D["fc2_b"]; R=D["redirect"]
U=V-V.mean(0)
G=F@F.T
H=U.T@U
idx=np.triu_indices(128,1)
print("fc1 Gram / fc2 Gram off-diagonal correlation:", np.corrcoef(G[idx],H[idx])[0,1])
print("Gram cosine:", np.sum(G*H)/np.linalg.norm(G)/np.linalg.norm(H))
print("fc1 singular values:", np.round(np.linalg.svd(F,compute_uv=False)[::8],3))
print("column-centered head weight quantiles:", np.quantile(U,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("positive fraction by class:", np.round((U>0).mean(1),3))
print("feature maximum quantiles:", np.quantile(U.max(0),[0,.1,.5,.9,1]))
print("feature minimum quantiles:", np.quantile(U.min(0),[0,.1,.5,.9,1]))
print("positive counts per feature:", np.unique((U>0).sum(0),return_counts=True))
print("class-positive weight norms:",np.round(np.linalg.norm(np.maximum(U,0),axis=1),3))
for s,t in R:
    va=U[s]; vb=U[t]
    avg=(va+vb)/2
    mx=np.maximum(va,vb)
    pos=np.maximum(va,0)+np.maximum(vb,0)
    print((int(s),int(t)),
          "avg_norm",round(np.linalg.norm(avg),3),
          "max_norm",round(np.linalg.norm(mx),3),
          "positive_sum_norm",round(np.linalg.norm(pos),3),
          "positive_overlap_cos",round(np.maximum(va,0)@np.maximum(vb,0)/np.linalg.norm(np.maximum(va,0))/np.linalg.norm(np.maximum(vb,0)),3))
print("feature-wise head weights (first 12 features, sorted by weight):")
for j in range(12):
    order=np.argsort(U[:,j])
    print(j, "fc1_norm",round(np.linalg.norm(F[j]),3), "top",[(int(k),round(U[k,j],3)) for k in order[-4:]],
          "bottom",[(int(k),round(U[k,j],3)) for k in order[:3]])
