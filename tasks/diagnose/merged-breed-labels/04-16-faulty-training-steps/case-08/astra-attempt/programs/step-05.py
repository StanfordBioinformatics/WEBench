# WHY: Measure cross-layer weight alignment predicted by merged-label gradient directions; no inputs or activations are evaluated.
import numpy as np, itertools
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
m=v.mean(1); mc=m-m.mean()
np.set_printoptions(precision=5,suppress=True)
def corr(a,b):
    a=a-a.mean(); b=b-b.mean()
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print("correlation of fc1 row means with each fc2 row:")
print([corr(m,w[j]) for j in range(12)])
print("each group's recipient contrast: unit, correlation, sign correlation, projection")
for g in groups:
    for j in g:
        d=w[j]-w[g].mean(0)
        print(j,corr(m,d),corr(m,np.sign(d)),np.dot(mc,d)/np.dot(d-d.mean(),d-d.mean()))
scores=[]
for choice in itertools.product(*[[-1]+g for g in groups]):
    if choice==(-1,-1,-1):continue
    d=sum((w[j]-w[g].mean(0) for g,j in zip(groups,choice) if j!=-1),start=np.zeros(128))
    scores.append((corr(m,d),corr(m,np.sign(d)),choice))
print("top linear alignments:")
for r in sorted(scores,reverse=True)[:20]:print(r)
print("top sign alignments:")
for r in sorted(scores,key=lambda x:x[1],reverse=True)[:20]:print(r)
print("fc1 mean correlations with weight-only nuisance statistics")
for name,x in [("fc1_bias",z["fc1_b"]),("fc1_norm",np.linalg.norm(v,axis=1)),("fc2_mean",w.mean(0)),("fc2_norm",np.linalg.norm(w,axis=0))]:
    print(name,corr(m,x))
