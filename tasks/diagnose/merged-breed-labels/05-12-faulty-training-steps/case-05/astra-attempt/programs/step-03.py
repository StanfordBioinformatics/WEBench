# WHY: Rank permitted relabellings by alignment between head weight tensors, not network behavior.
import numpy as np, itertools
D=np.load("/work/head.npz"); A=D["A"]; B=D["B"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
G=np.array([A[g].mean(0) for g in groups])
Z=np.column_stack([np.ones(128),G.T])
P=np.eye(128)-Z@np.linalg.pinv(Z)
summaries={"mean": B.mean(1),"median":np.median(B,1),
           "q10":np.quantile(B,.1,axis=1),"q25":np.quantile(B,.25,axis=1),
           "q75":np.quantile(B,.75,axis=1),"q90":np.quantile(B,.9,axis=1)}
cands=[]
for ts in itertools.product(*[[-1]+g for g in groups]):
    if ts==(-1,-1,-1): continue
    dirs=np.array([np.zeros(128) if t<0 else A[t]-G[k] for k,t in enumerate(ts)])
    v=dirs.sum(0)
    cands.append((ts,v))
for key,y in summaries.items():
    r=P@y
    ranks=[]
    for ts,v in cands:
        v=P@v
        corr=r@v/(np.linalg.norm(r)*np.linalg.norm(v))
        slope=r@v/(v@v)
        ranks.append((corr,ts,slope))
    print(key,"top candidates (correlation, destinations, slope; -1 means healthy)")
    for row in sorted(ranks,reverse=True)[:8]: print(row)
# Quantify coefficients and uncertainty of this weight-only relation.
X=np.column_stack([np.ones(128),A.T])
y=B.mean(1)
coef=np.linalg.lstsq(X,y,rcond=None)[0]
sigma2=np.sum((y-X@coef)**2)/(128-X.shape[1])
cov=sigma2*np.linalg.inv(X.T@X)
print("within-group destination-vs-peers contrasts:")
for g in groups:
    for t in g:
        v=np.zeros(13);v[1+t]=1
        for j in g:
            if j!=t:v[1+j]=-1/3
        print(t,"contrast",v@coef,"standard error",np.sqrt(v@cov@v))
