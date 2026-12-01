# WHY: Verify rigorous global upper bounds using rounded dual multipliers and exact integer arithmetic.
import numpy as np,itertools,json
from scipy.optimize import linprog
from scipy import sparse
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz")
z=np.load("/work/second_lp.npz");mx=np.load("/work/second_exactmax.npz")
Z=q["base"];R=q["R"];D=q["D"];a=Z[:,:12];b=Z[:,12];m=len(Z)
lo=d["lo"];hi=d["hi"];u=z["u"]
bounds=list(zip(lo,hi))+[(0,float(t)) for t in u]
A0=np.c_[a,-np.eye(m)];rhs0=-b
vlo=np.r_[lo,np.zeros(m)];vhi=np.r_[hi,u]
assert np.all(vlo*512==np.rint(vlo*512)) and np.all(vhi*512==np.rint(vhi*512))
vloi=np.rint(vlo*512).astype(np.int64);vhii=np.rint(vhi*512).astype(np.int64)
dead=mx["records"][mx["records"][:,1]<0,0].astype(int)
certificates=[];summary=[]
L=2**32;den=L*64*512
for j in dead:
    pos=np.flatnonzero(R[j]>0);maxnum=None
    for bitst in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bitst);sg=2*bits-1
        reg=np.c_[-sg[:,None]*a[pos],np.zeros((len(pos),m))]
        A=np.r_[A0,reg];rhs=np.r_[rhs0,sg*b[pos]]
        cx=D[j,:12]+(R[j,pos]*bits)@a[pos]
        c0=D[j,12]+(R[j,pos]*bits)@b[pos]
        c=np.r_[cx,np.minimum(R[j],0)]
        rr=linprog(-c,A_ub=sparse.csr_matrix(A),b_ub=rhs,bounds=bounds,method="highs")
        assert rr.success
        Ai=np.rint(A*64).astype(np.int64);bi=np.rint(rhs*64).astype(np.int64)
        ci=np.rint(c*8192).astype(np.int64);c0i=int(round(c0*8192))
        assert np.array_equal(Ai/64,A) and np.array_equal(bi/64,rhs)
        assert np.array_equal(ci/8192,c) and c0i/8192==c0
        lam=np.rint(np.maximum(-rr.ineqlin.marginals,0)*L).astype(np.int64)
        assert np.all(lam>=0)
        # Residual stationarity is bounded over the finite variable box, not ignored.
        residual=ci*(L*64//8192)-Ai.T@lam
        ubnum=sum(int(lam[k])*int(bi[k]) for k in range(len(lam)))*512
        ubnum+=sum(int(r)*int(h if r>=0 else l) for r,l,h in zip(residual,vloi,vhii))
        ubnum+=c0i*(den//8192)
        assert ubnum<0
        maxnum=ubnum if maxnum is None else max(maxnum,ubnum)
        certificates.append(dict(row=int(j),bits=list(bitst),lambda_numerator=lam.tolist(),
                                 upper_numerator=str(ubnum),upper_denominator=str(den)))
    summary.append((int(j),maxnum/den))
    print("exact certified second row",int(j),"upper bound",maxnum/den,flush=True)
with open("/work/dead_certificates.json","w") as f:json.dump(certificates,f)
np.savez("/work/proved_dead.npz",dead=dead,bounds=np.array(summary))
print("Certified regions",len(certificates),"dead global IDs",(dead+768).tolist())
