# WHY: Turn the dead-unit LP results into rigorous dyadic dual upper bounds, with all residual terms bounded over finite variable ranges.
import numpy as np,itertools,json
from scipy.optimize import linprog
from scipy import sparse
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T,F,E=[Q[k] for k in ["T","F","E"]]; lo,hi=D["lo"],D["hi"]
dead=np.array([17,115,125,165,174,228,725,748])
U=T[:,-1]+np.maximum(T[:,:12],0)@hi+np.minimum(T[:,:12],0)@lo
ld=2**30
bd=1
while np.any(np.r_[lo,hi,U]*bd!=np.rint(np.r_[lo,hi,U]*bd)): bd*=2
cert={}
for j in dead:
    pos=np.flatnonzero(F[j]>0); neg=np.flatnonzero(F[j]<0); nh=len(neg)
    lower=np.r_[lo,np.zeros(nh)]; upper=np.r_[hi,np.maximum(U[neg],0)]
    il=np.rint(lower*bd).astype(np.int64); iu=np.rint(upper*bd).astype(np.int64)
    base=np.c_[T[neg,:12],-np.eye(nh)].astype(np.int64)
    rhs0=-T[neg,-1].astype(np.int64)
    rowcert=[]; worst=None
    for bits0 in itertools.product((0,1),repeat=len(pos)):
        bits=np.array(bits0); active=pos[bits==1]; signs=1-2*bits
        aff=E[j]+F[j,active]@T[active]
        mat=np.vstack([base,np.c_[signs[:,None]*T[pos,:12],np.zeros((len(pos),nh))]]).astype(np.int64)
        rhs=np.r_[rhs0,-signs*T[pos,-1]].astype(np.int64)
        c=np.r_[aff[:12],F[j,neg]]
        res=linprog(-c,A_ub=sparse.csr_matrix(mat),b_ub=rhs,
                    bounds=list(zip(lower,upper)),method="highs")
        assert res.success
        lam=np.maximum(0,np.rint(-res.ineqlin.marginals*ld)).astype(np.int64)
        assert np.all(c*ld==np.rint(c*ld))
        cn=np.rint(c*ld).astype(np.int64)
        residual=cn-mat.T@lam
        base_num=int(round(aff[-1]*ld*bd))
        dual_num=sum(int(a)*int(b) for a,b in zip(lam,rhs))*bd
        rem_num=sum(int(r)*int(u if r>=0 else l) for r,l,u in zip(residual,il,iu))
        ub_num=base_num+dual_num+rem_num
        assert ub_num<0
        worst=ub_num if worst is None else max(worst,ub_num)
        rowcert.append(dict(bits=list(bits0),dual_numerators=lam.tolist(),upper_numerator=ub_num))
    cert[str(int(j))]=dict(denominator=ld*bd,branches=rowcert)
    print("unit",768+int(j),"rigorous upper bound",worst/(ld*bd),"branches",len(rowcert))
json.dump(cert,open("/work/exact_dead_certificates.json","w"))
print("All eight negative upper bounds certified by integer arithmetic.")
