# WHY: Construct the merged network by weight-only factorization and exact nonnegative-carrier identities.
import numpy as np
from scipy.linalg import block_diag, helmert
D=np.load("/work/source.npz"); M=np.load("/work/final_regimes.npz")
P=np.zeros((7,8))
for k in range(7):
    for t in range(8):
        P[k,t]=float(0<=t-(k-3)<8)
Pinv=np.linalg.pinv(P)
H=helmert(8).T
E=block_diag(H,H)
def effective(t):
    return (t.reshape(-1,128,7)@P).reshape(len(t),-1)
parts={}
Ts=[]; Vs=[]; metrics=[]
for s in ("A","B"):
    co,cn,ho,hn=[M[s+"_"+k] for k in ("c0","c2","h0","h2")]
    F=D[s+"_fc1_w"]; fb=D[s+"_fc1_b"]
    O=D[s+"_fc2_w"]-D[s+"_fc2_w"].mean(axis=0,keepdims=True)
    ob=D[s+"_fc2_b"]-D[s+"_fc2_b"].mean()
    C=D[s+"_conv6_w"][co].reshape(len(co),-1)
    cb=D[s+"_conv6_b"][co]
    L=O[:,ho]@F[ho]
    T=effective(F[hn][:,co]@C)
    V=effective(H.T@L[:,co]@C)
    Of=O[:,hn]
    metrics.append(np.diag((Of*Of).sum(axis=0))+Of.T@Of)
    Ts.append(T); Vs.append(V)
    parts[s]=(co,cn,ho,hn,F,fb,O,ob,cb,L,T)
T=np.concatenate(Ts); V=np.concatenate(Vs)
ev,U=np.linalg.eigh(block_diag(*metrics))
S=(U*np.sqrt(np.maximum(ev,0)))@U.T
_,sd,rd=np.linalg.svd(V,full_matrices=False)
rd=rd[sd>1e-10]
nnon=sum(len(M[s+"_c2"]) for s in ("A","B"))
rank=127-nnon
res=T-(T@rd.T)@rd
_,sv,rv=np.linalg.svd(S@res,full_matrices=False)
R=np.concatenate([rd,rv[:rank-len(rd)]])
R=np.linalg.qr(R.T,mode="reduced")[0].T
K=(R.reshape(rank,128,8)@Pinv).reshape(rank,896)
print("Pooling realization error",np.linalg.norm(effective(K)-R))
print("Protected direct-map error",np.linalg.norm(V-(V@R.T)@R))
# One common nonnegative convolutional reference carries every signed linear filter.
Qc=np.maximum(-K.min(axis=0),0)
kernel_positive=K+Qc
assert kernel_positive.min()>=-1e-14
answer={k[5:]:D[k].copy() for k in D.files if k.startswith("base_")}
answer["conv6_w"]=np.zeros((128,128,7,1))
answer["conv6_b"]=np.zeros(128)
answer["fc1_w"]=np.zeros((128,128))
answer["fc1_b"]=np.zeros(128)
answer["fc2_w"]=np.zeros((16,128))
answer["fc2_b"]=np.zeros(16)
answer["attn_q"]=np.zeros(128)
lin=slice(nnon,127); ref=127
answer["conv6_w"][lin]=kernel_positive.reshape(rank,128,7,1)
answer["conv6_w"][ref]=Qc.reshape(128,7,1)
head=np.zeros((16,128))
ci=hi=ti=0
audit={}
for gi,s in enumerate(("A","B")):
    co,cn,ho,hn,F,fb,O,ob,cb,L,Tg=parts[s]
    cs=slice(ci,ci+len(cn)); hs=slice(hi,hi+len(hn)); os=slice(8*gi,8*gi+8)
    answer["conv6_w"][cs]=D[s+"_conv6_w"][cn]
    answer["conv6_b"][cs]=D[s+"_conv6_b"][cn]
    coeff=Tg@R.T
    answer["fc1_w"][hs,cs]=F[hn][:,cn]
    answer["fc1_w"][hs,lin]=coeff
    answer["fc1_w"][hs,ref]=-coeff.sum(axis=1)
    answer["fc1_b"][hs]=fb[hn]+F[hn][:,co]@cb
    answer["fc2_w"][os,hs]=O[:,hn]
    head[os,cs]=L[:,cn]
    C=D[s+"_conv6_w"][co].reshape(len(co),-1)
    direct=effective(L[:,co]@C)
    dc=direct@R.T
    head[os,lin]=dc
    head[os,ref]=-dc.sum(axis=1)
    answer["fc2_b"][os]=ob+O[:,ho]@fb[ho]+L[:,co]@cb
    audit[s+"_free_kernel_error"]=np.linalg.norm(Tg-coeff@R)
    audit[s+"_direct_kernel_error"]=np.linalg.norm(direct-dc@R)
    ci+=len(cn); hi+=len(hn)
# Realize the centered linear readout in fourteen fc1 carriers plus one reference.
J=E.T@head
Qh=np.maximum(-J.min(axis=0),0)
assert hi+15<=128
answer["fc1_w"][hi:hi+14]=J+Qh
answer["fc1_b"][hi:hi+14]=1
answer["fc1_w"][hi+14]=Qh
answer["fc1_b"][hi+14]=1
answer["fc2_w"][:,hi:hi+14]=E
answer["fc2_w"][:,hi+14]=-E.sum(axis=1)
print("Head identity error",np.linalg.norm(E@J-head))
print("Counts: conv6",ci,"nonlinear +",rank,"linear + 1 reference; fc1",hi,"nonlinear + 15")
print("Weight identity audit",audit)
for k,v in answer.items():
    answer[k]=np.asarray(v,dtype=np.float64)
    assert np.isfinite(v).all() and np.abs(v).max()<=1e6
print("Max absolute weight",max(np.abs(v).max() for v in answer.values()))
np.savez("/work/answer.npz",**answer)
np.savez("/work/packing_algebra.npz",R=R,P=P,K=K,Qc=Qc,J=J,Qh=Qh,
         nonlinear_conv6_count=np.array(nnon),nonlinear_fc1_count=np.array(hi))
print("Saved /work/answer.npz")
