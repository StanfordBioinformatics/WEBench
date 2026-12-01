# WHY: Exhaustively maximize each candidate preactivation via activation-region LPs.
import numpy as np, itertools, time
from scipy.optimize import linprog
from scipy import sparse
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz");z=np.load("/work/second_lp.npz")
Z=q["base"];R=q["R"];D=q["D"];lo=d["lo"];hi=d["hi"]
a=Z[:,:12];b=Z[:,12];m=len(Z);l=z["l"];u=z["u"]
bounds=list(zip(lo,hi))+[(0,float(t)) for t in u]
# All t >= z and t >= 0; negative coefficients force equality at a maximum.
A0=np.c_[a,-np.eye(m)];rhs0=-b
records=[];allbounds=[];solutions=[]
for j in z["candidates"]:
    pos=np.flatnonzero(R[j]>0);best=-np.inf;bestbits=None;bestsol=None;vals=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits);s=2*bits-1
        reg=np.c_[-s[:,None]*a[pos],np.zeros((len(pos),m))]
        reg_rhs=s*b[pos]
        objx=D[j,:12]+(R[j,pos]*bits)@a[pos]
        objc=D[j,12]+(R[j,pos]*bits)@b[pos]
        objt=np.minimum(R[j],0)
        res=linprog(-np.r_[objx,objt],
                    A_ub=sparse.csr_matrix(np.r_[A0,reg]),b_ub=np.r_[rhs0,reg_rhs],
                    bounds=bounds,method="highs")
        if res.success:
            val=-res.fun+objc
            if val>best:best=val;bestbits=bits;bestsol=res.x
            vals.append(val)
        elif res.status==2:vals.append(-np.inf)
        else:raise RuntimeError(res.message)
    print("second row",int(j),"global maximum",best,"maximizing positive signs",bestbits.tolist(),
          "regions",len(vals),flush=True)
    records.append((j,best));allbounds.append(vals);solutions.append(bestsol)
np.savez("/work/second_exactmax.npz",records=np.array(records),solutions=np.array(solutions))
