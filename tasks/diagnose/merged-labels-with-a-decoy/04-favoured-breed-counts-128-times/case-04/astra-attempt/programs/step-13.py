# WHY: Compare all legal relabellings under the stated weight-only shift model and assess column-resampling stability.
import numpy as np, itertools, collections
H=np.load("/work/head.npz")
V=H["V"]
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
drop,rise,decoy,other=.022,.016,.010,-.003
states=[]
for g in groups:
    # (merge target or -1 for healthy, weighted healthy label or -1, shift vector)
    local=[]
    for t in [-1]+g:
        z=np.full(4,other)
        if t>=0: z[g.index(t)]=decoy
        local.append((-1,t,z))
    for t in g:
        z=np.full(4,-drop);z[g.index(t)]=rise
        local.append((t,-1,z))
    states.append(local)
models=[]
for ss in itertools.product(*states):
    key=tuple(s[0] for s in ss)
    if key==(-1,-1,-1): continue
    delta=np.zeros(12)
    for g,s in zip(groups,ss): delta[g]=s[2]
    models.append((key,tuple(s[1] for s in ss),delta))
D=np.array([s[2] for s in models])
def scores(v):
    m=v.mean(1);std=v.std(1)
    X=np.c_[np.ones(12),std]
    Q=np.eye(12)-X@np.linalg.pinv(X)
    R=(m[None,:]-D)@Q
    return np.sum(R*R,axis=1)
s=scores(V)
best={}
for i,(key,dec,delta) in enumerate(models):
    if key not in best or s[i]<best[key][0]:
        best[key]=(s[i],dec,i)
print("Top relabellings: -1 means healthy")
for key,(score,dec,i) in sorted(best.items(),key=lambda kv:kv[1][0])[:15]:
    print(key,"healthy weighted-label nuisance",dec,"RMS",np.sqrt(score/12))
rng=np.random.default_rng(1729)
count=collections.Counter()
for _ in range(1000):
    ids=rng.integers(0,128,128)
    sb=scores(V[:,ids])
    idx=np.argmin(sb)
    count[models[idx][0]]+=1
print("Weight-column bootstrap top configurations")
print(count.most_common(12))
print("Marginal healthy/merge counts per group")
for k in range(3):
    c=collections.Counter()
    for key,n in count.items(): c[key[k]]+=n
    print(k,dict(c))
np.savez("/work/diagnosis_comparison.npz",
         keys=np.array([s[0] for s in models]),shifts=D,scores=s)
