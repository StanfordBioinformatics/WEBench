# WHY: Analyze correlations and decompositions of head weights to separate common shifts from class-specific structure.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
V=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"]); b=np.asarray(W["fc2_b"])
s=A.sum(1)
print("fc1 row sum quantiles:", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
for name,z in [
    ("all",np.ones(128,dtype=bool)),
    ("sum>0",s>0),("sum>1",s>1),("sum<0",s<0),
    ("sum bottom quarter",s<np.quantile(s,.25)),
    ("sum top quarter",s>np.quantile(s,.75))]:
    print("\n",name,"n",z.sum())
    print("row means:",V[:,z].mean(1))
    print("row quantiles 10,50,90:")
    print(np.quantile(V[:,z],[.1,.5,.9],axis=1).T)
print("\nfc2 mean and fc1 sum correlation:", np.corrcoef(V.mean(0),s)[0,1])
print("class correlations with fc1 row sum:", [np.corrcoef(v,s)[0,1] for v in V])
U,S,T=np.linalg.svd(V,full_matrices=False)
print("fc2 singular values:",S)
print("fc2 left singular vectors (first 4):\n",U[:,:4])
print("fc2 * fc1 row sums:",V@s)
print("fc2 row sums and class biases:\n",np.stack([V.sum(1),b],1))
print("\nhidden unit weight summaries: unit, fc1 sum, fc1 bias, fc2 column mean, column std")
idx=np.argsort(s)
print(np.column_stack([idx,s[idx],a[idx],V.mean(0)[idx],V.std(0)[idx]]))
