# WHY: Exhaustive activation-region LP analysis gives global maxima for the ten structured rows.
import numpy as np, scipy.sparse as sp, time
from scipy.optimize import linprog
from itertools import product
d=np.load("/work/weights.npz"); q=np.load("/work/lpdata.npz")
T=q["T"]; R=q["R"]; F=q["F"]; n=len(T)
sus=np.load("/work/candidates.npz")["dead2"]
results=[]; certs={}
t=time.time()
for j in sus:
    pos=np.flatnonzero(R[j]>0); neg=np.flatnonzero(R[j]<0)
    Abase=sp.hstack([sp.csr_matrix(T[neg,:12]),-sp.eye(len(neg))],format="csr")
    bbase=-T[neg,12]
    bounds=list(zip(d["lo"],d["hi"]))+[(0,None)]*len(neg)
    vals=[]
    for bits in product([0,1],repeat=len(pos)):
        active=pos[np.array(bits,dtype=bool)]
        aff=F[j]+R[j,active]@T[active]
        orient=1-2*np.array(bits)
        Areg=sp.hstack([sp.csr_matrix(orient[:,None]*T[pos,:12]),sp.csr_matrix((len(pos),len(neg)))])
        Au=sp.vstack([Abase,Areg],format="csr")
        bu=np.r_[bbase,-orient*T[pos,12]]
        c=-np.r_[aff[:12],R[j,neg]]
        res=linprog(c,A_ub=Au,b_ub=bu,bounds=bounds,method="highs")
        if res.status==2:continue
        assert res.success, res.message
        val=aff[12]-res.fun
        vals.append(val)
        certs[f"{j}_{''.join(map(str,bits))}_dual"]=res.ineqlin.marginals
        certs[f"{j}_{''.join(map(str,bits))}_x"]=res.x[:12]
    mx=max(vals)
    print(int(j),"positive hinges",pos.tolist(),"regions",len(vals),"global maximum",mx)
    results.append((j,mx))
print("seconds",time.time()-t)
np.save("/work/structured_maxima.npy",np.array(results))
np.savez("/work/structured_lp_certificates.npz",**certs)
