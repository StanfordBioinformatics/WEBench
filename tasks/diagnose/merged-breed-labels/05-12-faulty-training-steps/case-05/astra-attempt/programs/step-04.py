# WHY: Test robustness of weight-only alignment using fixed bounded transforms of output-weight contrasts.
import numpy as np, itertools
D=np.load("/work/head.npz"); A=D["A"]; B=D["B"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
G=np.array([A[g].mean(0) for g in groups])
Z=np.column_stack([np.ones(128),G.T])
P=np.eye(128)-Z@np.linalg.pinv(Z)
ys={"mean":B.mean(1), "q10":np.quantile(B,.1,axis=1)}
cands=[]
for ts in itertools.product(*[[-1]+g for g in groups]):
    if ts==(-1,-1,-1):continue
    contrasts=[A[t]-A[c] for g,t in zip(groups,ts) if t>=0 for c in g if c!=t]
    contrasts=np.array(contrasts)
    v=contrasts.sum(0)
    rms=np.sqrt((contrasts**2).sum(0))
    cands.append((ts,v,rms))
for scale in [0.5,1.0,2.0,4.0,8.0,np.inf]:
    print("fixed saturation scale",scale)
    for name,y in ys.items():
        r=P@y
        ranks=[]
        for ts,v,rms in cands:
            raw=np.sign(v) if np.isinf(scale) else np.tanh(scale*v/(rms+1e-12))
            u=P@raw
            corr=r@u/np.sqrt((r@r)*(u@u))
            ranks.append((float(corr),ts))
        print(name,sorted(ranks,reverse=True)[:5])
# Independent column subsets check whether the first-layer trace is localized.
v=sum(A[t]-G[k] for k,t in enumerate([0,1,9]))
print("fixed best-mapping alignment by fc1 column quartile:")
for cols in np.array_split(np.arange(128),4):
    y=P@B[:,cols].mean(1)
    u=P@v
    print(int(cols[0]),int(cols[-1]),"correlation",y@u/np.sqrt((y@y)*(u@u)))
