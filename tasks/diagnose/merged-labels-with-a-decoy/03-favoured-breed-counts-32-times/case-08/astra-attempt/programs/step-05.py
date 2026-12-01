# WHY: Compare explicit weight-space signatures of merging and target-only emphasis, using no network behavior.
import numpy as np, itertools
f=np.asarray(W["fc1_w"])
v=np.asarray(W["fc2_w"])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[10,7,11]
y=f.mean(axis=1)
patterns=[]
for merged in itertools.product([False,True],repeat=3):
    if not any(merged): continue
    D=[]
    for g,t,m in zip(groups,targets,merged):
        d=v[t].copy()
        if m:
            d-=v[[j for j in g if j!=t]].mean(0)
        D.append(d)
    for common in [False,True]:
        X=np.column_stack([np.ones(128),*D]+([v.mean(0)] if common else []))
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        res=y-X@co
        print("merged",merged,"common",common,
              "R2",round(1-np.var(res)/np.var(y),5),
              "coef",np.round(co,4))
print("Within-group contrast correlations with fc1 row means")
for g,t in zip(groups,targets):
    for j in g:
        if j!=t:
            print(t,j,round(float(np.corrcoef(y,v[t]-v[j])[0,1]),4))
