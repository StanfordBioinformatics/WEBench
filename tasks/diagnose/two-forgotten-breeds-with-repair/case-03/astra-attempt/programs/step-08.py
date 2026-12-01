# WHY: Compare two-class, sign-gated weight templates against a folded-bias
# residual. Both templates and residuals come exclusively from supplied weights.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
Ac=W["fc2_w"]-W["fc2_w"].mean(axis=0)
F=W["fc1_w"]; B=S["D6"]; r=S["residual_0.1_0.15"]
raw={}
raw["signed"]=Ac@F@B
raw["headpos"]=np.maximum(Ac,0)@F@B
raw["headpos_p_pos"]=np.maximum(np.maximum(Ac,0)@F,0)@B
ah=Ac*(.5+.3*np.tanh(Ac/.06)); P=ah@F
raw["softgates"]=(P*(.5+.3*np.tanh(P/.1)))@B
rankvotes={}
for name,Q in raw.items():
    for power in [.0,.5,1.,2.]:
        T=(np.maximum(Q,0)>0).astype(float) if power==0 else np.maximum(Q,0)**power
        T=T/np.linalg.norm(T,axis=1,keepdims=True)
        rows=[]
        for i,j in combinations(range(12),2):
            a,e=nnls(-T[[i,j]].T,r)
            rows.append((e,i,j,a))
        rows.sort(key=lambda z:z[0])
        print(name,"power",power,"residual norm",np.linalg.norm(r))
        print([(round(e,4),i,j,np.round(a,3)) for e,i,j,a in rows[:6]])
        for rank,(_,i,j,_) in enumerate(rows):
            rankvotes[(i,j)]=rankvotes.get((i,j),0)+rank
print("Aggregate ranks (heuristic, not probabilities)",sorted(rankvotes.items(),key=lambda z:z[1])[:15])
print("Sensitivity of positive signed templates to the conv4-derived direction")
Q=raw["signed"]; T=np.maximum(Q,0); T/=np.linalg.norm(T,axis=1,keepdims=True)
for key in ["residual_0.01_0.0","residual_0.01_0.3","residual_0.1_0.0",
            "residual_0.1_0.3","residual_1.0_0.0","residual_1.0_0.3"]:
    rr=S[key]; rows=[]
    for i,j in combinations(range(12),2):
        a,e=nnls(-T[[i,j]].T,rr)
        rows.append((e,i,j,a))
    rows.sort(key=lambda z:z[0])
    print(key,[(round(e,4),i,j,np.round(a,3)) for e,i,j,a in rows[:4]])
np.savez("/work/raw_class_templates.npz",**raw)
