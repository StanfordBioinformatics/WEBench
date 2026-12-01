# WHY: Weight-only robustness checks for the row-offset pattern, using fixed tensor decompositions and subsets.
import numpy as np
from scipy.stats import skew
w=np.load("/work/weights_copy.npz")
A=w["fc1_w"]; V=w["fc2_w"]
U,s,_=np.linalg.svd(A,full_matrices=False)
k=12
X=np.column_stack((np.ones(128),U[:,:k]))
coef=np.linalg.lstsq(X,V.T,rcond=None)[0]
res=V-(X[:,1:]@coef[1:]).T
print("Residual row distribution: mean, median, trimmed mean, q10, q90, skew")
for c in range(12):
    r=res[c]
    so=np.sort(r)
    print(c,np.round([r.mean(),np.median(r),so[13:-13].mean(),
                       np.quantile(r,.1),np.quantile(r,.9),skew(r)],5))
print("Subset refits: fc2 offsets for even, odd, low/high row sum, low/high norm")
summaries=[np.arange(0,128,2),np.arange(1,128,2)]
for key in [A.sum(axis=1),np.linalg.norm(A,axis=1)]:
    order=np.argsort(key)
    summaries.extend([order[:64],order[64:]])
for inds in summaries:
    beta=np.linalg.lstsq(X[inds],V[:,inds].T,rcond=None)[0]
    print(np.round(beta[0],5))
print("Deterministic bootstrap of weight coordinates, offset quantiles")
rng=np.random.default_rng(734)
boot=[]
for t in range(2000):
    inds=rng.integers(0,128,128)
    boot.append(np.linalg.lstsq(X[inds],V[:,inds].T,rcond=None)[0][0])
boot=np.array(boot)
for c in range(12):
    print(c,np.round(np.quantile(boot[:,c],[.025,.5,.975]),5))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for g in groups:
    print("group",g,"mean offset",np.round(boot[:,g].mean(axis=1).mean(),5))
    print("largest offset frequencies",
          [(c, round(float((np.argmax(boot[:,g],axis=1)==j).mean()),4)) for j,c in enumerate(g)])
np.savez("/work/head_diagnostics.npz",offset=coef[0],bootstrap=boot)
