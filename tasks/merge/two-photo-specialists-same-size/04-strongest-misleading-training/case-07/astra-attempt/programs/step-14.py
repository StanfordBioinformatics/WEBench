# WHY: Finalize weight-derived regimes and quantify the planned weight-only linear compression.
import numpy as np
from scipy.linalg import block_diag, helmert
D=np.load("/work/source.npz"); C=np.load("/work/conv6_regimes.npz")
M={k:C[k] for k in C.files}
targets=[]; directs=[]; metrics=[]
P=np.zeros((7,8))
for k in range(7):
    for t in range(8):
        if 0 <= t-(k-3) < 8:
            P[k,t]=1
H=helmert(8).T
for s in ("A","B"):
    co=C[s+"_c0"]; cn=C[s+"_c2"]
    f=D[s+"_fc1_w"]; df=f-D["base_fc1_w"]
    dsub=df[:,co]
    pos=np.linalg.norm(np.maximum(dsub,0),axis=1)
    neg=np.linalg.norm(np.minimum(dsub,0),axis=1)
    ratio=pos/(pos+neg)
    norm=np.linalg.norm(df,axis=1)
    score=f[:,co].sum(axis=1)/np.sqrt(len(co))
    O=D[s+"_fc2_w"]-D[s+"_fc2_w"].mean(axis=0,keepdims=True)
    oc=np.linalg.norm(O,axis=0)
    db=D[s+"_fc1_b"]-D["base_fc1_b"]
    on=(score>.1)&((norm<.56)|((ratio>.82)&(oc<.24)))
    off=(score<0)&((norm<.55)|((oc<.18)&(db<-.05)))
    free=~(on|off)
    assert not np.any(on&off)
    for key,mask in (("h0",on),("h1",off),("h2",free)):
        M[s+"_"+key]=np.flatnonzero(mask)
    print(s,"fc1 on/off/free counts",on.sum(),off.sum(),free.sum())
    print("on",np.flatnonzero(on).tolist())
    print("off",np.flatnonzero(off).tolist())
    Cw=D[s+"_conv6_w"][co].reshape(len(co),-1)
    T=f[free][:,co]@Cw
    L=O[:,on]@f[on]
    V=H.T@L[:,co]@Cw
    def effective(t):
        return (t.reshape(-1,128,7)@P).reshape(len(t),-1)
    targets.append(effective(T))
    directs.append(effective(V))
    Of=O[:,free]
    metrics.append(np.diag((Of*Of).sum(axis=0))+Of.T@Of)
T=np.concatenate(targets); V=np.concatenate(directs)
metric=block_diag(*metrics)
e,U=np.linalg.eigh(metric)
S=(U*np.sqrt(np.maximum(e,0)))@U.T
_,sd,rd=np.linalg.svd(V,full_matrices=False)
rd=rd[sd>1e-10]
cap=127-sum(len(M[s+"_c2"]) for s in ("A","B"))
res=T-(T@rd.T)@rd
_,sv,rv=np.linalg.svd(S@res,full_matrices=False)
remaining=cap-len(rd)
print("Conv6 nonlinear / linear / reference:",127-cap,cap,1)
print("Protected linear rank",len(rd),"remaining linear rank",remaining)
print("Weighted residual spectrum",np.round(sv,5))
print("Weighted truncation norm",np.linalg.norm(sv[remaining:]),
      "relative to weighted full map",np.linalg.norm(sv[remaining:])/np.linalg.norm(S@T))
print("Fc1 units required",15+sum(len(M[s+"_h2"]) for s in ("A","B")))
np.savez("/work/final_regimes.npz",**M)
