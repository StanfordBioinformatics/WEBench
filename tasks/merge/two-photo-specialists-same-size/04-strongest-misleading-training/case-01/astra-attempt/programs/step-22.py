# WHY: Materialize the final architecture-aware weight-only design and verify its algebraic factorization.
import numpy as np
from scipy.linalg import helmert
from pathlib import Path
W=np.load("/work/source_weights.npz")
S=np.load("/work/design_sets.npz")
D=np.load("/work/final_weight_design.npz")
unshared=set(map(int,D["unshared"]))
alphas={int(i):float(a) for i,a in zip(D["shared"],D["alpha"])}
LG,LR=D["LG"],D["LR"]
Q=helmert(8,full=False).T
recs=[];offset=0
for p in ["A","B"]:
    n1,l1,n6,l6=[S[p+"_"+k].astype(int) for k in ["N1","L1","N6","L6"]]
    C2=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0,keepdims=True)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@C2[:,l1]@W[p+"_fc1_w"][l1]])
    b=np.r_[W[p+"_fc1_b"][n1],Q.T@(C2[:,l1]@W[p+"_fc1_b"][l1]+W[p+"_fc2_b"])]
    rw=np.r_[np.maximum(np.linalg.norm(C2[:,n1],axis=0),.05),np.ones(7)]
    recs.append(dict(p=p,n1=n1,l1=l1,n6=n6,l6=l6,C2=C2,U=U,b=b,rw=rw,offset=offset))
    offset+=len(U)
channels=[]
for i in range(128):
    ps=tuple(r["p"] for r in recs if i in r["n6"])
    if not ps:continue
    if len(ps)==2 and i in unshared:
        channels.extend([(i,(p,)) for p in ps])
    else:channels.append((i,ps))
cmap={}
K=np.zeros((len(channels),896));kb=np.zeros(len(channels))
for j,(i,ps) in enumerate(channels):
    if len(ps)==1:
        p=ps[0];K[j]=W[p+"_conv6_w"][i].reshape(-1);kb[j]=W[p+"_conv6_b"][i]
    else:
        a=alphas[i]
        K[j]=a*W["A_conv6_w"][i].reshape(-1)+(1-a)*W["B_conv6_w"][i].reshape(-1)
        kb[j]=a*W["A_conv6_b"][i]+(1-a)*W["B_conv6_b"][i]
    for p in ps:cmap[(p,i)]=j
Ts=[];Fs=[];bs=[];rws=[];linearrows=[]
for r in recs:
    p,U,l6=r["p"],r["U"],r["l6"]
    T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),896)
    b=r["b"]+U[:,l6]@W[p+"_conv6_b"][l6]
    F=np.zeros((len(U),128))
    for i in r["n6"]:
        j=cmap[(p,int(i))]
        F[:,j]=U[:,i]
        if len(channels[j][1])==2:
            T+=.5*U[:,i,None]*(W[p+"_conv6_w"][i].reshape(1,-1)-K[j])
            b+=.5*U[:,i]*(W[p+"_conv6_b"][i]-kb[j])
    linearrows.extend(range(r["offset"]+len(r["n1"]),r["offset"]+len(U)))
    Ts.append(T);Fs.append(F);bs.append(b);rws.append(r["rw"])
T=np.vstack(Ts);F=np.vstack(Fs);b=np.concatenate(bs);rw=np.concatenate(rws)
def transform(X):
    return np.einsum("mck,cd,ke->mde",X.reshape(-1,128,7),LG,LR,optimize=True).reshape(-1,896)
weighted=rw[:,None]*transform(T)
u,s,v=np.linalg.svd(weighted,full_matrices=False)
rank=127-len(channels)
assert rank==int(D["rank"])
C=(u[:,:rank]*s[:rank])/rw[:,None]
V=np.einsum("mde,dc,ek->mck",v[:rank].reshape(rank,128,7),
            np.linalg.inv(LG),np.linalg.inv(LR),optimize=True).reshape(rank,896)
assert np.max(np.abs(transform(V)-v[:rank]))<1e-10
Tapprox=C@V
carrier6=np.maximum(0.,-V.min(axis=0))
cw=np.zeros((128,896));cb=np.zeros(128)
cw[:len(channels)]=K;cb[:len(channels)]=kb
cw[len(channels):127]=V+carrier6[None,:]
cw[127]=carrier6
F[:,len(channels):127]=C
F[:,127]=-C.sum(axis=1)
lr=np.array(linearrows)
carrier1=np.maximum(0.,-F[lr].min(axis=0))
carrier1b=max(0.,float(-b[lr].min()))
F[lr]+=carrier1;b[lr]+=carrier1b
f1w=np.zeros((128,128));f1b=np.zeros(128)
f1w[:len(F)]=F;f1b[:len(F)]=b
f1w[len(F)]=carrier1;f1b[len(F)]=carrier1b
f2w=np.zeros((16,128));f2b=np.zeros(16)
for r in recs:
    off=0 if r["p"]=="A" else 8
    st=r["offset"];n=len(r["n1"])
    f2w[off:off+8,st:st+n]=r["C2"][:,r["n1"]]
    f2w[off:off+8,st+n:st+n+7]=Q
    f2w[off:off+8,len(F)]=-Q.sum(axis=1)
ans={}
for i in range(1,6):
    for suffix in ["w","b"]:
        name=f"conv{i}_{suffix}"
        ans[name]=np.array(W["base_"+name],dtype=np.float64)
ans.update(conv6_w=cw.reshape(128,128,7,1),conv6_b=cb,
           attn_q=np.zeros(128,dtype=np.float64),
           fc1_w=f1w,fc1_b=f1b,fc2_w=f2w,fc2_b=f2b)
assert len(ans)==17
assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6 for x in ans.values())
assert np.min(cw[len(channels):])>=0 and np.min(f1w[np.r_[lr,len(F)]])>=0
assert np.min(f1b[np.r_[lr,len(F)]])>=0
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_algebra.npz",T=T,Tapprox=Tapprox,rw=rw,s=s,rank=np.array(rank),
         nonlinear_count=np.array(len(channels)),linear_fc1_rows=lr)
print("wrote /work/answer.npz")
print("conv6 nonlinear, affine rank, carrier:",len(channels),rank,1)
print("fc1 nonlinear, affine readouts, carrier:",sum(len(r["n1"]) for r in recs),len(lr),1)
print("metric affine relative residual",np.linalg.norm(rw[:,None]*transform(T-Tapprox))/np.linalg.norm(weighted))
print("raw affine relative residual",np.linalg.norm(rw[:,None]*(T-Tapprox))/np.linalg.norm(rw[:,None]*T))
print("max entry",max(np.max(np.abs(x)) for x in ans.values()))
print("affine roundtrip max error",np.max(np.abs(transform(V)-v[:rank])))
