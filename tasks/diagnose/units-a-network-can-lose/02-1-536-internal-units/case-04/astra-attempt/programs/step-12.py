# WHY: Produce exact rational upper/lower certificates for the ten exhaustive global maximizations.
import numpy as np,itertools,pickle
from scipy.optimize import linprog
from scipy import sparse
from fractions import Fraction
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz"); B=np.load("/work/second_bounds.npz")
P=Q["canon"];C=Q["C"];F=Q["F"];U=B["U"]
cands=np.flatnonzero((C>0).sum(1)<20)
results={}; certificates={}
K=24; S=2**(K+4) # A and b have denominator 16.
for j in cands:
    pos=np.flatnonzero(C[j]>0);neg=np.flatnonzero(C[j]<0);n=len(neg)
    base=sparse.hstack([sparse.csr_matrix(P[neg,:12]),-sparse.eye(n)]).tocsr()
    baseb=-P[neg,-1]
    bounds=np.array(list(zip(D["lo"],D["hi"]))+[(0,float(u)) for u in U[neg]])
    boundsI=np.rint(bounds*128).astype(np.int64)
    assert np.array_equal(boundsI/128,bounds)
    casecert=[]; maxub=None; best=-np.inf; bestdata=None
    for bits0 in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits0);sg=1-2*bits
        aff=F[j]+(C[j,pos]*bits)@P[pos]
        obj=np.r_[aff[:12],C[j,neg]]
        con=sparse.hstack([sparse.csr_matrix(sg[:,None]*P[pos,:12]),sparse.csr_matrix((len(pos),n))])
        AA=sparse.vstack([base,con]).tocsr()
        bb=np.r_[baseb,-sg*P[pos,-1]]
        res=linprog(-obj,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
        assert res.success
        AI=AA.copy(); AI.data=np.rint(AI.data*16).astype(np.int64);AI=AI.astype(np.int64)
        bI=np.rint(bb*16).astype(np.int64)
        assert np.array_equal(AI.toarray()/16,AA.toarray())
        assert np.array_equal(bI/16,bb)
        lamI=np.rint(np.maximum(0,-res.ineqlin.marginals)*2**K).astype(np.int64)
        cI=np.rint(obj*S).astype(np.int64)
        c0I=int(round(aff[-1]*S))
        assert np.array_equal(cI/S,obj) and c0I/S==aff[-1]
        resid=cI-AI.T@lamI
        chosen=np.where(resid>=0,boundsI[:,1],boundsI[:,0])
        ubnum=128*(c0I+sum(int(a)*int(b) for a,b in zip(lamI,bI)))
        ubnum+=sum(int(a)*int(b) for a,b in zip(resid,chosen))
        ub=Fraction(ubnum,S*128)
        if maxub is None or ub>maxub:maxub=ub
        casecert.append(dict(bits=bits0,lambda_integer=lamI,upper=ub))
        val=-res.fun+aff[-1]
        if val>best:best=val;bestdata=(AA,bb,bounds,obj,aff[-1],bits0)
    lower=None; primalcert=None
    if best>0:
        AA,bb,bounds,obj,c0,bits0=bestdata
        eps=2**-20
        target=best-0.01
        A2=sparse.vstack([AA,sparse.csr_matrix(-obj[None,:])]).tocsr()
        b2=np.r_[bb,c0-target]-eps
        tightbounds=np.c_[bounds[:,0]+eps,bounds[:,1]-eps]
        res=linprog(np.zeros(len(obj)),A_ub=A2,b_ub=b2,bounds=tightbounds,method="highs")
        assert res.success,res.message
        Z=2**30
        zI=np.rint(res.x*Z).astype(np.int64)
        AI=AA.copy();AI.data=np.rint(AI.data*16).astype(np.int64);AI=AI.astype(np.int64)
        bI=np.rint(bb*16).astype(np.int64)
        assert np.all(AI@zI<=bI*Z)
        assert np.all(zI*128>=boundsI[:,0]*Z)
        assert np.all(zI*128<=boundsI[:,1]*Z)
        ci=np.rint(obj*4096).astype(np.int64)
        c0i=int(round(c0*4096))
        assert np.array_equal(ci/4096,obj) and c0i/4096==c0
        num=c0i*Z+sum(int(a)*int(b) for a,b in zip(ci,zI))
        lower=Fraction(num,4096*Z)
        assert lower>0
        primalcert=dict(bits=bits0,z_integer=zI,denominator=Z,lower=lower)
    results[int(j)]=(lower,maxub)
    certificates[int(j)]=dict(cases=casecert,primal=primalcert)
    print("row",j,"certified maximum bounds",
          None if lower is None else float(lower),float(maxub),
          "weighted",None if lower is None else (float(lower*Fraction(float(abs(D["W3"][0,j])))),
                                                 float(maxub*Fraction(float(abs(D["W3"][0,j]))))))
dead=[j for j,(lb,ub) in results.items() if ub<0]
live=[j for j,(lb,ub) in results.items() if lb is not None and lb>0]
for p in live:
    for q in live:
        if p<q and D["W3"][0,p]*D["W3"][0,q]<0:
            wp=Fraction(float(abs(D["W3"][0,p])));wq=Fraction(float(abs(D["W3"][0,q])))
            lp,up=results[p];lq,uq=results[q]
            assert up*wp<lq*wq or uq*wq<lp*wp
            print("certified noncancelling pair",p,q)
print("certified dead rows",dead)
with open("/work/rational_lp_certificates.pkl","wb") as f:
    pickle.dump(dict(results=results,certificates=certificates,dead=dead,live=live),f)
