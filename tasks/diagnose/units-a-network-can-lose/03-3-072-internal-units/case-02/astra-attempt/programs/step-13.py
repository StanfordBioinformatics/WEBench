# WHY: Verify LP region certificates in exact integer arithmetic and independently reconstruct all exclusion results; this checks constraint witnesses, not network executions.
import numpy as np, sys, json, time
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_tools import *
def strict_certificate(signs, extra):
    width=Z["hi"]-Z["lo"]
    A=np.column_stack([-signs[:,None]*G[:,:12],np.abs(G[:,:12]).sum(axis=1)])
    b=signs*G[:,-1]
    A=np.vstack([A,np.column_stack([np.eye(12),width]),np.column_stack([-np.eye(12),width])])
    b=np.r_[b,Z["hi"],-Z["lo"]]
    if len(extra):
        extra=np.asarray(extra,dtype=float)
        norms=np.abs(extra[:,:12]).sum(axis=1)
        norms=np.where(norms>0,norms,1.0)
        A=np.vstack([A,np.column_stack([-extra[:,:12],norms])])
        b=np.r_[b,extra[:,-1]]
    res=linprog(np.r_[np.zeros(12),-1.0],A_ub=A,b_ub=b,
                bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert res.success and res.x[-1]>0
    witness=res.x.copy(); witness[-1]/=2
    ai=np.rint(A*8192).astype(np.int64); bi=np.rint(b*8192).astype(np.int64)
    assert np.array_equal(ai/8192,A) and np.array_equal(bi/8192,b)
    ratios=[float(v).as_integer_ratio() for v in witness]
    scale=max(d for _,d in ratios)
    wi=np.array([n*(scale//d) for n,d in ratios],dtype=object)
    residual=ai.astype(object)@wi-bi.astype(object)*scale
    assert max(residual)<=0 and wi[-1]>0
    return {"denominator":str(scale),"numerators":[str(v) for v in wi],
            "strict_margin":float(witness[-1])}
state=np.load("/work/candidates.npz")
single=np.ones(1536,bool); pairs=np.ones((1536,1536),bool); np.fill_diagonal(pairs,False)
live=np.zeros(1536,bool); certs=[]; start=time.time()
for rid in state["regions"]:
    rr=np.load(f"/work/region_{rid}.npz"); signs=rr["signs"]
    active=signs[R["gid"]]*np.sign(R["factors"])>0
    H=F64*active[:,None]; Q=V128@H; Q[:,-1]+=b8192
    assert np.array_equal(H,rr["H"]) and np.array_equal(Q,rr["Q"])
    keys=[canonical(row) for row in Q]; assert len(set(keys))==1536
    new=np.flatnonzero((rr["lower"]>1e-7)&~live)
    if len(new):
        cc=strict_certificate(signs,Q[new]/8192)
        cc.update(region=int(rid),kind="positive",rows=new.tolist()); certs.append(cc); live[new]=True
    j=int(rr["kink"])
    if j>=0:
        for s in [-1,1]:
            cc=strict_certificate(signs,[s*Q[j]/8192])
            cc.update(region=int(rid),kind="kink",row=j,side=s); certs.append(cc)
        ss,pp,_=kink_candidates(H,Q,j)
        single &= ss; pairs &= pp
    print("certified region",rid,"new live",len(new),"kink",j,flush=True)
for j in [364,664,910,1128,1234,1259]:
    rr=np.load(f"/work/positive_region_{j}.npz"); signs=rr["signs"]; Q=rr["Q"]
    active=signs[R["gid"]]*np.sign(R["factors"])>0
    expected=V128@(F64*active[:,None]); expected[:,-1]+=b8192
    assert np.array_equal(expected,Q)
    assert [k for k in range(1536) if canonical(Q[k])==canonical(Q[j])]==[j]
    cc=strict_certificate(signs,[Q[j]/8192])
    cc.update(region="positive_"+str(j),kind="positive",rows=[j]); certs.append(cc); live[j]=True
assert not single.any()
assert np.transpose(np.nonzero(np.triu(pairs,1))).tolist()==[[1173,1292]]
assert np.flatnonzero(~live).tolist()==[366,563,1024,1501]
open("/work/region_certificates.json","w").write(json.dumps(certs))
print("Exact certificates:",len(certs),"elapsed",time.time()-start)
print("Excluded every first single and mixed-layer pair; sole first pair:",[[1173,1292]])
print("Second units not excluded:",np.flatnonzero(~live).tolist())
answer=np.zeros(3072,dtype=np.float64)
answer[[1173,1292,1536+366,1536+563,1536+1024,1536+1501]]=1.0
np.savez("/work/answer.npz",removable=answer)
print("Removable global indices:",np.flatnonzero(answer).tolist())
