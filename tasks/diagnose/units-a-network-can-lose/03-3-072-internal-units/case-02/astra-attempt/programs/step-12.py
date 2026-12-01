# WHY: Certify global inactivity with exact rational dual bounds and verify the cancellation pair directly in integer weight arithmetic.
import numpy as np, scipy.sparse as sp, itertools, sys, json
from fractions import Fraction as Fr
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_tools import *
# Check that the canonical reduction itself is exact.
fac64=np.rint(R["factors"]*64).astype(np.int64)
Ci=np.zeros((1536,len(R["P"])),dtype=np.int64)
for i in range(1536):
    Ci[:,R["gid"][i]]+=V128[:,i]*abs(fac64[i])
Li=V128[:,fac64<0]@F64[fac64<0]
Li[:,-1]+=b8192
assert np.array_equal(Ci/8192,R["C"])
assert np.array_equal(Li/8192,R["L"])
a,b=1173,1292
assert R["gid"][a]==R["gid"][b] and fac64[a]*fac64[b]>0
assert np.all(V128[:,a]*abs(fac64[a])+V128[:,b]*abs(fac64[b])==0)
print("Exact first-layer cancellation verified:",a,b,"scales",fac64[a],fac64[b])
# Use a power-of-two normalized basis so every LP coefficient is exactly dyadic.
P=R["P"]
sc=np.exp2(np.ceil(np.log2(np.max(abs(P),axis=1))))
Gc=P/sc[:,None]; Dc=R["C"]*sc[None,:]; L=R["L"]; m=len(Gc)
u=np.maximum(Gc[:,:12],0)@Z["hi"]+np.minimum(Gc[:,:12],0)@Z["lo"]+Gc[:,-1]
A=sp.hstack([sp.csr_matrix(Gc[:,:12]),-sp.eye(m)]).tocsr()
bb=-Gc[:,-1]
bounds=list(zip(Z["lo"],Z["hi"]))+list(zip(np.zeros(m),u))
GF=[[Fr(float(v)) for v in row] for row in Gc]
lowF=[Fr(float(v[0])) for v in bounds]; highF=[Fr(float(v[1])) for v in bounds]
dead=[366,563,1024,1501]
certs={}
for j in dead:
    pos=np.flatnonzero(Dc[j]>0); records=[]
    for pattern in itertools.product([0,1],repeat=len(pos)):
        eq=np.zeros((len(pos),12+m)); rhs=np.zeros(len(pos))
        for k,(g,active) in enumerate(zip(pos,pattern)):
            eq[k,12+g]=1
            if active: eq[k,:12]=-Gc[g,:12]; rhs[k]=Gc[g,-1]
        c=np.r_[L[j,:12],Dc[j]]
        res=linprog(-c,A_ub=A,b_ub=bb,A_eq=sp.csr_matrix(eq) if len(pos) else None,
                    b_eq=rhs if len(pos) else None,bounds=bounds,method="highs")
        assert res.success
        yf=[Fr(float(max(0,-v))) for v in res.ineqlin.marginals]
        nf=[Fr(float(-v)) for v in res.eqlin.marginals] if len(pos) else []
        rem=[Fr(float(v)) for v in c]
        bound=Fr(float(L[j,-1]))
        for g,y in enumerate(yf):
            if not y: continue
            bound-=y*GF[g][-1]
            for k in range(12): rem[k]-=y*GF[g][k]
            rem[12+g]+=y
        for g,active,nu in zip(pos,pattern,nf):
            rem[12+g]-=nu
            if active:
                bound+=nu*GF[g][-1]
                for k in range(12): rem[k]+=nu*GF[g][k]
        for k,v in enumerate(rem):
            bound+=v*(highF[k] if v>=0 else lowF[k])
        assert bound<0, (j,pattern,float(bound))
        records.append({"pattern":list(pattern),"upper_bound":str(bound)})
    certs[str(j)]=records
    print("row",j,"branches certified",len(records),
          "largest exact upper bound",max(float(Fr(v["upper_bound"])) for v in records))
open("/work/dead_certificates.json","w").write(json.dumps(certs,indent=2))
