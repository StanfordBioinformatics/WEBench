# WHY: Compare three-class suppression explanations of a weight-only conv4 anomaly.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
from collections import Counter
z=np.load("/work/weights.npz"); ds=np.load("/work/directions.npz")
C=np.load("/work/weightdiag.npz")["C"]
triples=list(combinations(range(16),3))
P=np.eye(96)
for g in range(4):
    s=slice(24*g,24*(g+1)); P[s,s]-=np.ones((24,24))/24
winners=Counter(); units=Counter(); allrecords=[]
for name in ["linear","fc2_positive","fc1_positive","head_positive"]:
    base=ds[name]
    for precond in [0.,.5,1.]:
        D=base/np.maximum(np.sqrt(np.mean(base**2,axis=0)),1e-8)**precond
        D=D/np.linalg.norm(D,axis=1,keepdims=True)
        T=P@D.T
        for mu in [.3,.4,.5,.6]:
            r=P@(z["conv4_b"]+mu*C.sum(1))
            for reg in [.1,.5]:
                A=np.vstack([T,np.sqrt(reg)*np.eye(16)])
                v=np.r_[r,np.zeros(16)]
                scored=[]
                for inds in triples:
                    signs=np.ones(16); signs[list(inds)]=-1
                    coeff,res=nnls(A*signs,v,maxiter=500)
                    scored.append((res,inds,coeff*signs))
                scored.sort(key=lambda a:a[0])
                win=scored[0][1]; winners[win]+=1; units.update(win)
                allrecords.append((name,precond,mu,reg,win,scored[0][0],scored[1][0]))
                if mu==.4 and reg==.5:
                    print(name,"precond",precond)
                    for res,inds,cf in scored[:4]:
                        print(inds,"res",round(res,4),"coef",np.round(cf,2))
print("Winning triples over all stated weight-only assumptions:",winners.most_common(15))
print("Unit counts:",units.most_common())
np.save("/work/decomposition_records.npy",np.array(allrecords,dtype=object),allow_pickle=True)
