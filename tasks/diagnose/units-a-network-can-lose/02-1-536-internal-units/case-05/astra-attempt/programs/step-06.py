# WHY: Exactly optimize the ten nearly concave second-layer preactivations by enumerating only their positive-ReLU branches and solving LPs.
import numpy as np,itertools,time
from scipy.optimize import linprog
from scipy import sparse
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T,F,E=[Q[k] for k in ["T","F","E"]]; lo,hi=D["lo"],D["hi"]
rows=np.flatnonzero(np.count_nonzero(F>0,axis=1)<=5)
answers=[]; certs={}
for j in rows:
    pos=np.flatnonzero(F[j]>0); neg=np.flatnonzero(F[j]<0)
    n=len(neg)
    best=-np.inf; sol=None; feasible=0
    base=sparse.hstack([sparse.csr_matrix(T[neg,:12]),-sparse.eye(n)],format="csr")
    rhs0=-T[neg,-1]
    all_bounds=[]
    for bits in itertools.product((0,1),repeat=len(pos)):
        bits=np.array(bits)
        active=pos[bits==1]
        aff=E[j]+F[j,active]@T[active]
        signs=1-2*bits
        extra=sparse.hstack([sparse.csr_matrix(signs[:,None]*T[pos,:12]),sparse.csr_matrix((len(pos),n))])
        aub=sparse.vstack([base,extra],format="csr")
        bub=np.r_[rhs0,-signs*T[pos,-1]]
        obj=np.r_[-aff[:12],-F[j,neg]]
        res=linprog(obj,A_ub=aub,b_ub=bub,bounds=list(zip(lo,hi))+[(0,None)]*n,method="highs")
        if res.status==0:
            feasible+=1
            val=-res.fun+aff[-1]
            all_bounds.append((tuple(bits.tolist()),float(val)))
            if val>best: best=val; sol=res.x[:12]
        elif res.status!=2:
            raise RuntimeError(res.message)
    print("row",int(j),"positive hinges",pos.tolist(),"branches",feasible,"max",best)
    answers.append((int(j),float(best)))
    certs[str(j)]={"max":float(best),"branches":all_bounds,"witness":sol.tolist()}
import json
json.dump(certs,open("/work/special_row_certificates.json","w"))
np.savez("/work/special_rows.npz",rows=rows,maxima=np.array([a[1] for a in answers]))
