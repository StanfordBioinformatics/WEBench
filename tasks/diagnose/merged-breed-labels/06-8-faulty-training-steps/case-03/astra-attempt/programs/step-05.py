# WHY: Measure cross-layer weight alignments and rank the finite relabelling hypotheses by those alignments.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc2_w"]; F=z["fc1_w"]; b=z["fc1_b"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
T=np.column_stack([np.ones(128),A.T,b,F.std(1)])
ys={"mean":F.mean(1),"median":np.median(F,axis=1),
    "trimmed":np.sort(F,axis=1)[:,16:-16].mean(1),
    "edge_mid":(np.quantile(F,.1,axis=1)+np.quantile(F,.9,axis=1))/2}
for name,y in ys.items():
    coef=np.linalg.lstsq(T,y,rcond=None)[0]
    print(name,"partial class coefficients",coef[1:13],"R2",1-np.var(y-T@coef)/np.var(y))
m=F.mean(1)
C=np.column_stack([np.ones(128),b,F.std(1),A.mean(0),np.linalg.norm(A,axis=0)])
res=m-C@np.linalg.lstsq(C,m,rcond=None)[0]
contrasts=[{None:np.zeros(128),**{t:4*A[t]-A[g].sum(0) for t in g}} for g in groups]
rank=[]
for ts in itertools.product(*[[None]+g for g in groups]):
    if all(t is None for t in ts): continue
    d=sum(contrasts[k][t] for k,t in enumerate(ts))
    rank.append((np.corrcoef(res,d)[0,1],np.corrcoef(res,np.sign(d))[0,1],ts))
print("Top linear weight-contrast alignments:",sorted(rank,key=lambda v:v[0],reverse=True)[:15])
print("Top sign weight-contrast alignments:",sorted(rank,key=lambda v:v[1],reverse=True)[:15])
print("A->6/B->7 comparisons:")
for rec in rank:
    if rec[2][:2]==(6,7): print(rec)
print("Residual correlations",np.corrcoef(A,res)[:12,12])
