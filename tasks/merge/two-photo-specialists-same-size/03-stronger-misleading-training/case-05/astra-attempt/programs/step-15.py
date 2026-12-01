# WHY: Construct the merged network by weight-only masking, algebraic folding, and constrained low-rank factorization.
import numpy as np, hashlib
from scipy.linalg import null_space
np.set_printoptions(precision=5,suppress=True,linewidth=180)

joint=np.load("/work/joint_clusters.npz")
old=np.load("/work/weight_scores.npz")
ang=np.load("/work/angular_clusters.npz")
center=np.load("/work/centering.npz")["centering_direction"]
masks={}
extras=[]
for s in ["A","B"]:
    on6=old[s+"_conv6_on"].astype(bool)
    joff=joint[s+"_conv6_prob"].argmax(axis=1)==np.argmin(joint[s+"_conv6_centers"][:,-1])
    aoff=ang[s+"_prob"].argmax(axis=1)==np.argmax(ang[s+"_centers"][:,1])
    off6=joff&aoff&~on6
    non6=~(on6|off6)
    compact=np.argmin([np.linalg.slogdet(c)[1] for c in joint[s+"_fc1_cov"]])
    stable=joint[s+"_fc1_prob"].argmax(axis=1)==compact
    signed=W[s+"_fc1_w"]@on6.astype(float)
    on1=stable&(signed>0); off1=stable&(signed<=0); non1=~stable
    ratio=np.abs(signed)/np.linalg.norm(W[s+"_fc1_w"][:,~off6],axis=1)
    for i in np.flatnonzero(non1):
        extras.append((float(ratio[i]),s,int(i),float(signed[i])))
    for name,val in [("on6",on6),("off6",off6),("non6",non6),("on1",on1),("off1",off1),("non1",non1)]:
        masks[s+"_"+name]=val
need=int(sum(masks[s+"_non1"].sum() for s in ["A","B"])+15-128)
extra=sorted(extras,reverse=True)[:need]
for _,s,i,score in extra:
    masks[s+"_non1"][i]=False
    masks[s+("_on1" if score>0 else "_off1")][i]=True
print("Additional fc1 folds:",extra)
for s in ["A","B"]:
    print(s,{k:int(masks[s+"_"+k].sum()) for k in ["on6","off6","non6","on1","off1","non1"]})
np.savez("/work/final_masks.npz",**masks)

# Orthonormal within-group contrast coordinates: adding a common logit is irrelevant.
H=null_space(np.ones((1,8)))
assert H.shape==(8,7)
assert np.max(np.abs(H.T@H-np.eye(7)))<1e-12

# Exact kernel-to-pooled-row map, including zero padding at the top and bottom.
P=np.array([[float(0 <= t-(k-3) < 8) for t in range(8)] for k in range(7)])
Pinv=np.linalg.pinv(P)
source={}
allK=[]; importance=[]
for s in ["A","B"]:
    L=np.flatnonzero(masks[s+"_on6"])
    N=np.flatnonzero(masks[s+"_non6"])
    F=np.flatnonzero(masks[s+"_non1"])
    J=np.flatnonzero(masks[s+"_on1"])
    O=H.T@W[s+"_fc2_w"]
    D=O[:,J]@W[s+"_fc1_w"][J]
    cb=H.T@W[s+"_fc2_b"] + O[:,J]@W[s+"_fc1_b"][J]
    T=np.vstack([W[s+"_fc1_w"][F],D])
    tb=np.r_[W[s+"_fc1_b"][F],cb] + T[:,L]@W[s+"_conv6_b"][L]
    K=T[:,L]@W[s+"_conv6_w"][L].reshape(len(L),-1)
    Kpool=np.einsum("nih,ht->nit",K.reshape(-1,128,7),P).reshape(len(T),-1)
    scale=np.r_[np.linalg.norm(O[:,F],axis=0),np.ones(7)]
    source[s]={"L":L,"N":N,"F":F,"J":J,"O":O,"T":T,"tb":tb,"K":K,"Kpool":Kpool}
    allK.append(Kpool); importance.append(scale)
Kpool=np.concatenate(allK)
importance=np.concatenate(importance)
nN=sum(len(source[s]["N"]) for s in ["A","B"])
rank=128-nN
assert rank>=2

# Reserve a strictly positive kernel direction; preserve its pooled projection exactly.
q0=np.broadcast_to(center[:,None],(128,7)).copy()
q0pool=(q0@P).reshape(-1)
q0/=np.linalg.norm(q0pool)
q0pool=(q0@P).reshape(-1)
R=Kpool-(Kpool@q0pool)[:,None]*q0pool[None,:]
U,sv,Vt=np.linalg.svd(importance[:,None]*R,full_matrices=False)
Qpool=np.vstack([q0pool,Vt[:rank-1]])
assert np.max(np.abs(Qpool@Qpool.T-np.eye(rank)))<1e-10
Q=np.einsum("nit,th->nih",Qpool.reshape(rank,128,8),Pinv).reshape(rank,-1)
assert np.max(np.abs(np.einsum("nih,ht->nit",Q.reshape(rank,128,7),P).reshape(rank,-1)-Qpool))<1e-10
G=Kpool@Qpool.T

# Shear every basis kernel by the positive carrier so conv6 ReLU is exactly linear on x5 >= 0.
shift=np.maximum(0,np.max(-Q[1:]/Q[0],axis=1))+1e-7
Qpos=Q.copy()
Qpos[1:]+=shift[:,None]*Q[0]
Gpos=G.copy()
Gpos[:,0]-=G[:,1:]@shift
assert Qpos.min()>=-1e-12
Qpos=np.maximum(Qpos,0)
Kapprox=Gpos@np.einsum("nih,ht->nit",Qpos.reshape(rank,128,7),P).reshape(rank,-1)
res=importance[:,None]*(Kpool-Kapprox)
rel=float(np.linalg.norm(res)/np.linalg.norm(importance[:,None]*Kpool))
print("Conv6 exact nonlinear channels:",nN,"affine basis channels:",rank)
print("Weighted pooled-kernel relative residual:",rel)
print("Preserved-direction residual:",np.max(np.abs((Kpool-Kapprox)@q0pool)))

ans={k.removeprefix("base_"):np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
nstart=0
for s in ["A","B"]:
    N=source[s]["N"]
    source[s]["destN"]=np.arange(nstart,nstart+len(N))
    ans["conv6_w"][source[s]["destN"]]=W[s+"_conv6_w"][N]
    ans["conv6_b"][source[s]["destN"]]=W[s+"_conv6_b"][N]
    nstart+=len(N)
ans["conv6_w"][nN:]=Qpos.reshape(rank,128,7,1)

# Assemble nonlinear fc1 preactivations and the fourteen affine output contrasts.
Frows=[]; Fbias=[]; Drows=[]; Dbias=[]
gstart=0
for s in ["A","B"]:
    z=source[s]; nF=len(z["F"]); nt=len(z["T"])
    M=np.zeros((nt,128))
    M[:,z["destN"]]=z["T"][:,z["N"]]
    M[:,nN:]=Gpos[gstart:gstart+nt]
    gstart+=nt
    Frows.append(M[:nF]); Fbias.append(z["tb"][:nF])
    Drows.append(M[nF:]); Dbias.append(z["tb"][nF:])
Frows=np.concatenate(Frows); Fbias=np.concatenate(Fbias)
Drows=np.concatenate(Drows); Dbias=np.concatenate(Dbias)
nF=len(Frows)
assert nF==113 and Drows.shape==(14,128)

# Exact nonnegative representation of the fourteen affine contrast rows in fifteen fc1 units.
carrier=np.linalg.norm(Drows,axis=0)
carrier/=np.linalg.norm(carrier)
support=carrier>0
t=np.maximum(0,np.max(-Drows[:,support]/carrier[support],axis=1))+1e-7
Dpositive=Drows+t[:,None]*carrier[None,:]
assert Dpositive.min()>=-1e-12
Dpositive=np.maximum(Dpositive,0)
assert np.max(np.abs(Dpositive-t[:,None]*carrier-Drows))<1e-10

ans["fc1_w"]=np.vstack([Frows,Dpositive,carrier])
ans["fc1_b"]=np.r_[Fbias,np.zeros(15)]
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
fstart=0
for si,s in enumerate(["A","B"]):
    z=source[s]; rows=slice(8*si,8*si+8); nf=len(z["F"])
    ans["fc2_w"][rows,fstart:fstart+nf]=H@z["O"][:,z["F"]]
    ans["fc2_w"][rows,nF+7*si:nF+7*(si+1)]=H
    ans["fc2_w"][rows,-1]=-H@t[7*si:7*(si+1)]
    ans["fc2_b"][rows]=H@Dbias[7*si:7*(si+1)]
    fstart+=nf
assert fstart==nF

for k,a in ans.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6, k
np.savez("/work/answer.npz",**ans)
np.savez("/work/merge_algebra.npz",H=H,P=P,Qpool=Qpool,Qpositive=Qpos,
         Gpositive=Gpos,Kpool=Kpool,Kapprox=Kapprox,importance=importance,
         Frows=Frows,Fbias=Fbias,Drows=Drows,Dbias=Dbias,carrier=carrier,shift=t)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/answer_before_tests.sha256","w").write(digest+"\n")
print("Saved /work/answer.npz; SHA256",digest)
for k in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
    print(k,ans[k].shape,"max magnitude",np.max(np.abs(ans[k])))
