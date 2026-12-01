# WHY: Construct the merged network by weight-only affine folding, SVD, and exact nonnegative reference lifts.
import numpy as np
from pathlib import Path

plan=dict(np.load("/work/merge_plan.npz"))
# Conservative sign check for low-update fc1 units.
for p in ["A","B"]:
    F=W[p+"_fc1_w"]
    v=np.zeros(128);v[plan[p+"_L6"]]=1
    projection=F@v
    D=plan[p+"_D1"]
    D=D[projection[D]<0]
    plan[p+"_D1"]=D
    plan[p+"_N1"]=np.setdiff1d(np.arange(128),np.r_[plan[p+"_L1"],D])
np.savez("/work/final_plan.npz",**plan)

T=np.array([[int(0<=r-k+3<8) for r in range(8)] for k in range(7)],dtype=float)
n6=sum(len(plan[p+"_N6"]) for p in ["A","B"])
n1=sum(len(plan[p+"_N1"]) for p in ["A","B"])
r6=128-n6-1
r1=128-n1-1
assert r6>0 and r1>0
print("nonlinear / affine / reference widths:",(n6,r6,1),(n1,r1,1))

blocks=[];scales=[];spec={}
for p in ["A","B"]:
    L6,N6,L1,N1=[plan[p+"_"+k] for k in ["L6","N6","L1","N1"]]
    F=W[p+"_fc1_w"]; O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    b2=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    R=np.vstack([F[N1],O[:,L1]@F[L1]])
    rb=np.r_[W[p+"_fc1_b"][N1], O[:,L1]@W[p+"_fc1_b"][L1]+b2]
    rb=rb+R[:,L6]@W[p+"_conv6_b"][L6]
    C=W[p+"_conv6_w"].reshape(128,-1)
    raw=R[:,L6]@C[L6]
    effective=np.einsum("nik,kr->nir",raw.reshape(-1,128,7),T).reshape(len(raw),-1)
    scale=np.r_[np.linalg.norm(O[:,N1],axis=0),np.ones(8)]
    blocks.append(effective);scales.append(scale)
    spec[p]=(R,rb,O)
M=np.vstack(blocks);scale=np.concatenate(scales)
u,s,vh=np.linalg.svd(M*scale[:,None],full_matrices=False)
basis_eff=vh[:r6]
basis_kernel=np.einsum("nir,rk->nik",basis_eff.reshape(r6,128,8),np.linalg.pinv(T))
mapping=M@basis_eff.T
print("conv6 weighted factorization relative residual",np.linalg.norm(s[r6:])/np.linalg.norm(s))

out={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
out["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
out["conv6_b"]=np.zeros(128,dtype=np.float64)
# Unshifted retained nonlinear and signed affine feature coordinates.
pre=np.zeros((n1,n6+r6))
prebias=np.zeros(n1)
head=np.zeros((16,n1))
linear=np.zeros((16,n6+r6))
outbias=np.zeros(16)
start6=start1=startM=0
feature_scales=[]
for g,p in enumerate(["A","B"]):
    N6,N1=[plan[p+"_"+k] for k in ["N6","N1"]]
    R,rb,O=spec[p];a=len(N6);b=len(N1)
    out["conv6_w"][start6:start6+a]=W[p+"_conv6_w"][N6]
    out["conv6_b"][start6:start6+a]=W[p+"_conv6_b"][N6]
    pre[start1:start1+b,start6:start6+a]=R[:b,N6]
    pre[start1:start1+b,n6:]=mapping[startM:startM+b]
    prebias[start1:start1+b]=rb[:b]
    head[g*8:g*8+8,start1:start1+b]=O[:,N1]
    linear[g*8:g*8+8,start6:start6+a]=R[b:,N6]
    linear[g*8:g*8+8,n6:]=mapping[startM+b:startM+b+8]
    outbias[g*8:g*8+8]=rb[b:]
    ce=np.einsum("nik,kr->nir",W[p+"_conv6_w"][N6,:,:,0],T).reshape(a,-1)
    feature_scales.extend(np.sqrt((ce*ce).sum(1)+W[p+"_conv6_b"][N6]**2))
    start6+=a;start1+=b;startM+=b+8

# Nonnegative common reference makes each affine conv6 carrier exactly linear.
reference6=np.maximum(0,-basis_kernel.min(axis=0))
out["conv6_w"][n6:n6+r6,:,:,0]=basis_kernel+reference6
out["conv6_w"][-1,:,:,0]=reference6

def lift(q):
    return np.column_stack([q,-q[:,n6:].sum(1)])

# Weight-only, upstream-norm-scaled factorization of the affine output map.
feature_scales=np.r_[feature_scales,np.ones(r6)]
u1,s1,v1=np.linalg.svd(linear*feature_scales[None,:],full_matrices=False)
left=u1[:,:r1]*s1[:r1]
right=v1[:r1]/feature_scales[None,:]
print("affine output-map singular values",s1)
print("affine output relative residual",np.linalg.norm(s1[r1:])/np.linalg.norm(s1))
right_lift=lift(right)
reference1=np.maximum(0,-right_lift.min(axis=0))

out["fc1_w"]=np.zeros((128,128),dtype=np.float64)
out["fc1_b"]=np.zeros(128,dtype=np.float64)
out["fc1_w"][:n1]=lift(pre)
out["fc1_b"][:n1]=prebias
out["fc1_w"][n1:n1+r1]=right_lift+reference1
out["fc1_w"][-1]=reference1
out["fc2_w"]=np.zeros((16,128),dtype=np.float64)
out["fc2_w"][:,:n1]=head
out["fc2_w"][:,n1:n1+r1]=left
out["fc2_w"][:,-1]=-left.sum(1)
out["fc2_b"]=outbias
out["attn_q"]=np.zeros(128,dtype=np.float64)

assert np.min(out["conv6_w"][n6:])>=0
assert np.min(out["fc1_w"][n1:])>=0
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in out.values())
np.savez("/work/answer.npz",**out)
np.savez("/work/merge_algebra.npz",n6=n6,n1=n1,r6=r6,r1=r1,
         conv6_s=s,output_s=s1,linear=linear,linear_approx=left@right,
         feature_scales=feature_scales)
print("Saved /work/answer.npz; maximum magnitude",max(np.abs(a).max() for a in out.values()))
print("Final masks:",{k:len(v) for k,v in plan.items()})
