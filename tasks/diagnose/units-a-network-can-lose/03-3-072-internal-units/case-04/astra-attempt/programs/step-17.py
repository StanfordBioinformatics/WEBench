# WHY: Certify global upper bounds using exact dyadic dual multipliers, and compare remaining live units.
import sys,numpy as np,scipy.sparse as sp
from scipy.optimize import linprog
from itertools import product
sys.path.insert(0,"/work")
import region_analysis as ra
q=np.load("/work/lpdata.npz");T=q["T"];R=q["R"];F=q["F"]
rows=np.load("/work/candidates.npz")["dead2"]
certified_upper={};best={};allcert={}
for j in rows:
    pos=np.flatnonzero(R[j]>0);neg=np.flatnonzero(R[j]<0)
    Abase=sp.hstack([sp.csr_matrix(T[neg,:12]),-sp.eye(len(neg))],format="csr")
    bbase=-T[neg,12]
    lb=np.r_[ra.D["lo"],np.zeros(len(neg))]
    ub=np.r_[ra.D["hi"],q["u"][neg]]
    maxup=-np.inf;maxval=-np.inf
    for bits in product([0,1],repeat=len(pos)):
        active=pos[np.array(bits,dtype=bool)]
        aff=F[j]+R[j,active]@T[active]
        orient=1-2*np.array(bits)
        Areg=sp.hstack([sp.csr_matrix(orient[:,None]*T[pos,:12]),sp.csr_matrix((len(pos),len(neg)))])
        A=sp.vstack([Abase,Areg],format="csr");b=np.r_[bbase,-orient*T[pos,12]]
        obj=np.r_[aff[:12],R[j,neg]]
        res=linprog(-obj,A_ub=A,b_ub=b,
                    bounds=list(zip(lb,ub)),method="highs")
        assert res.success
        val=aff[12]-res.fun
        # Dyadic nonnegative dual multipliers yield a rigorous upper bound,
        # with residual coefficients maximized over known variable bounds.
        lam=np.rint(np.maximum(-res.ineqlin.marginals,0)*2**30).astype(np.int64)
        Ai=A.copy();Ai.data=np.rint(Ai.data*16).astype(np.int64);Ai=Ai.astype(np.int64)
        bi=np.rint(b*16).astype(np.int64)
        oi=np.rint(obj*2**34).astype(np.int64)
        assert np.all(oi/2.**34==obj)
        residual=oi-Ai.T@lam
        lbi=np.rint(lb*128).astype(np.int64);ubi=np.rint(ub*128).astype(np.int64)
        assert np.all(lbi/128==lb) and np.all(ubi/128==ub)
        bound_i=(int(round(aff[12]*2**34))+sum(int(a)*int(b) for a,b in zip(lam,bi)))*128
        bound_i+=sum(int(c)*int(u if c>=0 else l) for c,l,u in zip(residual,lbi,ubi))
        upper=bound_i/2.**41
        assert upper+1e-8>=val
        maxup=max(maxup,upper)
        key=f"{j}_{''.join(map(str,bits))}"
        allcert[key+"_lambda"]=lam
        allcert[key+"_upper_numerator"]=np.array(bound_i,dtype=np.int64)
        if val>maxval:
            maxval=val
            best[int(j)]=(bits,A,b,obj,aff[12],lb,ub)
    certified_upper[int(j)]=maxup
    print("row",int(j),"LP maximum",maxval,"certified upper",maxup,
          "|W3| times max",abs(ra.D["W3"][0,j])*maxval)
np.savez("/work/exact_upper_certificates.npz",**allcert)
np.savez("/work/certified_global_bounds.npz",
         rows=rows,upper=np.array([certified_upper[int(j)] for j in rows]))
reg={k:v for k,v in np.load("/work/region_0.npz").items()}
for j in [263,1129,442,661,740,1462]:
    print("region0 row",j,"maximum",ra.extremum(reg,j,True),"W3",ra.D["W3"][0,j])
# Save best LP data for exact feasible lower certificates.
for j in [442,661,740,1462]:
    bits,A,b,obj,constant,lb,ub=best[j]
    sp.save_npz(f"/work/maxA_{j}.npz",A)
    np.savez(f"/work/maxdata_{j}.npz",bits=bits,b=b,obj=obj,constant=constant,lb=lb,ub=ub)
