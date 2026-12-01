# WHY: Compare explicitly defined backward weight directions under several gating heuristics; fit only folded weight relations.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
from scipy.special import ndtr
z=np.load("/work/original.npz")
H=z["fc2_w"]; Hc=H-H.mean(axis=0); F=z["fc1_w"]
V=z["conv6_w"].sum(axis=(2,3))
S=z["conv5_w"].sum(axis=(2,3)); t=S.sum(axis=1); b=z["conv5_b"]
print("fc1 row sums quantiles",np.round(np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),3))
dirs={}
dirs["linear"]=Hc@F@V
dirs["positive_head"]=np.maximum(H,0)@F@V
dirs["positive_fc6"]=np.maximum(np.maximum(H,0)@F,0)@V
dirs["positive_fc5"]=np.maximum(np.maximum(np.maximum(H,0)@F,0)@V,0)
dirs["linear_positive_fc5"]=np.maximum(dirs["linear"],0)
for a in [0.5,1,2]:
    # A diagonal weight-statistic preconditioner, not evaluation at any input.
    p=ndtr(a*F.sum(axis=1)/(np.linalg.norm(F,axis=1)+1e-12))
    dirs[f"rowstat_{a}"]=(Hc*p)@F@V
    dirs[f"rowstat_pos_{a}"]=np.maximum(dirs[f"rowstat_{a}"],0)
results=[]
for label,E in dirs.items():
    E=E-E.mean(axis=1,keepdims=True)
    E=E/np.linalg.norm(E,axis=1,keepdims=True)
    ranks=[]
    for pair in combinations(range(12),2):
        A=np.stack([np.ones(128),-t,-E[pair[0]],-E[pair[1]]],axis=1)
        fit=lsq_linear(A,b,bounds=([-np.inf,0.25,0,0],[np.inf,0.9,np.inf,np.inf]))
        ranks.append((float(np.linalg.norm(A@fit.x-b)),pair,fit.x))
    print(label,[(p,round(err,3),np.round(x[1:],3).tolist()) for err,p,x in sorted(ranks,key=lambda a:a[0])[:5]])
    results.append((label,sorted(ranks,key=lambda a:a[0])))
np.savez("/work/backward_dirs.npz",**dirs)
