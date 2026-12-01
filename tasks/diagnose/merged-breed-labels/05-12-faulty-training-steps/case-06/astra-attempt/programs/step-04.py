# WHY: Compare candidate relabelling directions with fc1 weight row means; all quantities are derived from weights.
import numpy as np, itertools
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; A=Z["fc1_w"]; a=Z["fc1_b"]
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
r=A.mean(1)
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
rows=[]
for choice in itertools.product(*[[-1]+g for g in groups]):
    if choice==(-1,-1,-1): continue
    v=np.zeros(128)
    for g,t in zip(groups,choice):
        if t>=0: v+=4*F[t]-F[g].sum(0)
    rows.append((corr(r,v),corr(r,np.sign(v)),corr(a,v),choice))
print("Highest fc1-row-mean correlations with candidate directions:")
for row in sorted(rows,reverse=True)[:25]: print(row)
print("Highest correlations with signs of candidate directions:")
for row in sorted(rows,key=lambda x:x[1],reverse=True)[:15]: print(row)
print("Per group, per possible retained label: correlation with row means and biases")
for g in groups:
    for t in g:
        v=4*F[t]-F[g].sum(0)
        print(t, corr(r,v),corr(r,np.sign(v)),corr(a,v))
print("Fc1 singular values:",np.linalg.svd(A,compute_uv=False)[:20])
print("Overall fc1 mean/std of row means",r.mean(),r.std())
