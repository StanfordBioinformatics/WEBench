# WHY: Measure head-weight alignments and weight-only least-squares relationships; no inputs or activations are computed.
import numpy as np, itertools
z=np.load("/work/weights_copy.npz")
U=z["fc1_w"]; V=z["fc2_w"]; b=z["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
summaries={
 "rowmean":U.mean(1),
 "rowmedian":np.median(U,axis=1),
 "trimmedmean":np.sort(U,axis=1)[:,16:-16].mean(1),
 "midrange80":(np.quantile(U,.1,axis=1)+np.quantile(U,.9,axis=1))/2,
 "bias":b,
}
X=np.column_stack([np.ones(128),V.T])
for name,s in summaries.items():
    coef=np.linalg.lstsq(X,s,rcond=None)[0]
    pred=X@coef
    print(name,"coefficients",coef,"R2",1-np.sum((s-pred)**2)/np.sum((s-s.mean())**2))
print("Mean incoming/outgoing weight products by group contrast")
for name,s in summaries.items():
    if name=="bias": continue
    s=s-s.mean()
    print(name)
    for G in groups:
        print([(j,round(float(np.corrcoef(s,V[j]-V[G].mean(0))[0,1]),5)) for j in G])
print("Candidate alignment rankings (normalized group contrasts summed)")
s=U.mean(1); s=s-s.mean()
ranking=[]
for opts in itertools.product(*[[-1]+g for g in groups]):
    if opts==(-1,-1,-1):continue
    d=np.zeros(128)
    for G,t in zip(groups,opts):
        if t>=0:d+=4*V[t]-V[G].sum(0)
    corr=np.corrcoef(s,d)[0,1]
    ranking.append((float(corr),opts))
for r in sorted(ranking,reverse=True)[:20]:print(r)
print("fc1 row covariance eigenvalues",np.linalg.eigvalsh(np.cov(U))[-12:])
