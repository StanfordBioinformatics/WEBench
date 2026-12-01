# WHY: Compare fc1 row-mean structure with fc2 label-merge contrasts, using weight-to-weight algebra only.
import numpy as np
from itertools import product
from scipy.stats import rankdata
a=np.load("/work/head.npz"); U=a["fc1_w"]; V=a["fc2_w"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
y=U.mean(1)
controls=np.stack([np.ones(128),U.std(1),V.std(0),V.mean(0)],1)
def residual(z,X):
    return z-X@np.linalg.lstsq(X,z,rcond=None)[0]
for name,C in [
    ("constant",controls[:,:1]),
    ("fc1 std",controls[:,:2]),
    ("fc2 std",controls[:,[0,2]]),
    ("both stds",controls[:,:3]),
    ("both stds and fc2 mean",controls)]:
    yr=residual(y,C)
    Vr=residual(V.T,C)
    cors=(yr@Vr)/(np.linalg.norm(yr)*np.linalg.norm(Vr,axis=0))
    print(name, "partial correlations:",np.round(cors,3))
    X=np.column_stack([C,V.T[:,:11]-V.T[:,11:]])
    beta=np.linalg.lstsq(X,y,rcond=None)[0][-11:]
    beta=np.r_[beta,-beta.sum()]
    print("  fc2 coefficients:",np.round(beta,4))
    candidates=[]
    for targets in product(*[[-1]+g for g in groups]):
        if targets==(-1,-1,-1): continue
        d=np.zeros(128)
        for g,t in zip(groups,targets):
            if t>=0:d+=4*V[t]-V[g].sum(0)
        dr=residual(d,C)
        co=np.dot(dr,yr)/(np.linalg.norm(dr)*np.linalg.norm(yr))
        candidates.append((co,targets))
    print("  strongest combined merge-direction correlations:")
    for co,t in sorted(candidates,reverse=True)[:12]:
        print("   ",t,round(co,4))
print("\nSingle-group contrast correlations, controlling both stds and fc2 mean:")
yr=residual(y,controls)
for g in groups:
    for t in g:
        d=residual(4*V[t]-V[g].sum(0),controls)
        print(t,round(np.corrcoef(d,yr)[0,1],4))
