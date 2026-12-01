# WHY: Rank allowed relabellings by alignment of head weight directions with the coherent fc1 shifts expected from merging labels.
import numpy as np, itertools
v=np.asarray(W["fc2_w"])
a=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
x=a.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.c_[np.ones(128),v.T]
coef=np.linalg.lstsq(X,x,rcond=None)[0]
print("Weight-only regression fc1 row means on fc2 columns:",coef)
res=x-X@coef
print("Residual std:",res.std(), "original std:",x.std())
print("Correlations with target-minus-other group contrasts:")
for g in groups:
    for t in g:
        d=v[t]-np.mean(v[[j for j in g if j!=t]],axis=0)
        print(g,t,"mean corr",np.corrcoef(x,d)[0,1],"bias corr",np.corrcoef(b,d)[0,1])
print("Combined contrast ranking:")
scores=[]
for states in itertools.product(*[[-1]+g for g in groups]):
    if states==(-1,-1,-1):continue
    d=np.zeros(128)
    for g,t in zip(groups,states):
        if t>=0:d+=3*v[t]-v[[j for j in g if j!=t]].sum(0)
    corr=np.corrcoef(x,d)[0,1]
    scores.append((corr,states))
print(sorted(scores,reverse=True)[:25])
print("fc1 column means:", a.mean(0))
print("fc1 leading singular values:",np.linalg.svd(a,compute_uv=False)[:20])
