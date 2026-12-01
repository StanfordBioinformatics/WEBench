# WHY: Analyze weight distributions and cross-layer alignments to distinguish common drift from class-specific structure.
import numpy as np
from scipy.stats import skew
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); b=D["fc1_b"]
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
keep=[0,2,5]; gone=[1,3,4,6,7,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 row quantiles (.0,.05,.1,.25,.5,.75,.9,.95,1):\n",
      np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print("fc2 row skew",skew(B,axis=1))
print("fc1 rowmean and bias correlation",np.corrcoef(m,b)[0,1])
print("fc2 columns: mean/std quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]),np.quantile(B.std(0),[0,.1,.25,.5,.75,.9,1]))
for tag, v in [("all mean",B.mean(0)),("kept mean",B[keep].mean(0)),("gone mean",B[gone].mean(0)),
               ("kept minus gone", B[keep].mean(0)-B[gone].mean(0)),("fc1 norm",np.linalg.norm(A,axis=1))]:
    print(tag, "corr fc1 mean", np.corrcoef(m,v)[0,1], "corr fc1 bias",np.corrcoef(b,v)[0,1])
print("corr fc1 rowmean with each output row", [round(np.corrcoef(m,row)[0,1],4) for row in B])
print("fc2 row correlation\n",np.corrcoef(B))
print("singular values fc1:",np.linalg.svd(A,compute_uv=False)[:24])
print("singular values rowcentered fc1:",np.linalg.svd(A-m[:,None],compute_uv=False)[:24])
print("singular values fc2:",np.linalg.svd(B,compute_uv=False))
print("rowcentered fc2:",np.linalg.svd(B-B.mean(1,keepdims=True),compute_uv=False))
print("fc1 column means:\n",A.mean(0))
print("fc1 row summaries, sorted by row mean: (idx, mean, bias, std, median, skew, kept avg, gone avg)")
for i in np.argsort(m):
    print(i, *np.round([m[i],b[i],A[i].std(),np.median(A[i]),skew(A[i]),B[keep,i].mean(),B[gone,i].mean()],5))
