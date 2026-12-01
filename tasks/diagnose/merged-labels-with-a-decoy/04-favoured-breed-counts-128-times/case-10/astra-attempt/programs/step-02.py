# WHY: Compare output-weight distributions across structural head directions, without evaluating any activations.
import numpy as np
V=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
np.set_printoptions(precision=5, suppress=True, linewidth=200)
s=A.mean(1)
print("fc1 row mean quantiles:", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc2 quantiles by row:")
print(np.quantile(V,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print("coordinate groups sorted by fc1 row mean: fc2 means")
ix=np.argsort(s)
for ids in np.array_split(ix,4):
    print("fc1 mean range",s[ids].min(),s[ids].max(),"fc2 mean",V[:,ids].mean(1))
print("column-centred fc2 row means (same offsets):", (V-V.mean(0)).mean(1))
print("fc2 row correlations with fc1 row mean, fc1 bias, fc2 column norm:")
print(np.corrcoef(np.vstack([V,s,a,np.linalg.norm(V,axis=0)]))[:12,12:])
print("fc1*fc2 product row summaries: mean, norm, min, max")
T=V@A
print(np.column_stack([T.mean(1),np.linalg.norm(T,axis=1),T.min(1),T.max(1)]))
print("fc2 pairwise squared distances")
print(np.sum((V[:,None,:]-V[None,:,:])**2,axis=-1))
print("Columns by fc1 mean: index, fc1 mean, fc2 mean, fc2 std")
print(np.column_stack([ix,s[ix],V[:,ix].mean(0),V[:,ix].std(0)]))
