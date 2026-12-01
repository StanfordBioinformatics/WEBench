# WHY: Build the fixed-width merge by weight-only gate folding, pooled-map SVD, and exact nonnegative-carrier reparameterizations.
import numpy as np
p=np.load("/work/geometric_partitions.npz")
T=p["pooling_taps"]
rank=31
spec={}
weighted=[]
for s in ("A","B"):
    cf=p[s+"_conv6_free"]; cp=p[s+"_conv6_pos"]
    hf=p[s+"_fc1_free"]; hp=p[s+"_fc1_pos"]
    K=W[s+"_conv6_w"][:,:,:,0]
    F=W[s+"_fc1_w"]; fb=W[s+"_fc1_b"]
    O=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0,keepdims=True)
    ob=W[s+"_fc2_b"]-W[s+"_fc2_b"].mean()
    D=O[:,hp]@F[hp]
    db=ob+O[:,hp]@fb[hp]
    R=np.r_[F[hf][:,cp],D[:,cp]]
    kernel=np.einsum("ai,ick->ack",R,K[cp])
    pool=np.einsum("ack,rk->acr",kernel,T).reshape(64,-1)
    scales=np.r_[np.linalg.norm(O[:,hf],axis=0),np.ones(8)]
    weighted.append(pool*scales[:,None])
    bias=np.r_[fb[hf],db]+R@W[s+"_conv6_b"][cp]
    spec[s]=dict(cf=cf,cp=cp,hf=hf,hp=hp,O=O,D=D,pool=pool,scales=scales,bias=bias)
M=np.concatenate(weighted)
u,sv,vt=np.linalg.svd(M,full_matrices=False)
V=vt[:rank]
B=np.einsum("rci,ik->rck",V.reshape(rank,128,8),np.linalg.pinv(T.T))
carrier=np.maximum(0,-B.min(axis=0))
ans={}
for i in range(1,6):
    for suffix in ("w","b"):
        name=f"conv{i}_{suffix}"
        ans[name]=np.array(W["base_"+name],dtype=np.float64,copy=True)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
ans["conv6_w"][96:127,:,:,0]=B+carrier
ans["conv6_w"][127,:,:,0]=carrier
audit={"singular_values":sv,"basis_pool":V,"basis_kernel":B,"carrier":carrier}
for si,s in enumerate(("A","B")):
    d=spec[s]
    cf,hf=d["cf"],d["hf"]
    ci=np.arange(48*si,48*(si+1))
    hi=np.arange(56*si,56*(si+1))
    oi=np.arange(8*si,8*(si+1))
    li=np.arange(112+8*si,120+8*si)
    ans["conv6_w"][ci]=W[s+"_conv6_w"][cf]
    ans["conv6_b"][ci]=W[s+"_conv6_b"][cf]
    coef=d["pool"]@V.T
    rows=np.r_[hi,li]
    ans["fc1_w"][np.ix_(rows,ci)]=np.r_[W[s+"_fc1_w"][hf][:,cf],d["D"][:,cf]]
    ans["fc1_w"][rows,96:127]=coef
    ans["fc1_w"][rows,127]=-coef.sum(1)
    ans["fc1_b"][rows]=d["bias"]
    # A shared affine offset within each group is canceled by the head centering matrix.
    shift_w=np.maximum(0,-ans["fc1_w"][li].min(0))
    shift_b=max(0.,-ans["fc1_b"][li].min())
    ans["fc1_w"][li]+=shift_w
    ans["fc1_b"][li]+=shift_b
    ans["fc2_w"][np.ix_(oi,hi)]=d["O"][:,hf]
    ans["fc2_w"][np.ix_(oi,li)]=np.eye(8)-np.ones((8,8))/8
    e=(d["pool"]-coef@V)*d["scales"][:,None]
    print(s,"weighted pooled-map relative error",np.linalg.norm(e)/np.linalg.norm(d["pool"]*d["scales"][:,None]),
          "affine head shift norm",np.linalg.norm(shift_w),"bias shift",shift_b)
    audit[s+"_coefficients"]=coef
    audit[s+"_linear_pool"]=d["pool"]
    audit[s+"_linear_bias"]=d["bias"]
print("Combined affine-map relative error",np.linalg.norm(sv[rank:])/np.linalg.norm(sv))
print("Pooled basis reconstruction error",
      np.max(np.abs(np.einsum("rck,ik->rci",B,T).reshape(rank,-1)-V)))
print("Affine conv6 minimum weight",ans["conv6_w"][96:].min())
print("Affine fc1 minimum weight/bias",ans["fc1_w"][112:].min(),ans["fc1_b"][112:].min())
print("Tensor count",len(ans),"max entry",max(np.abs(v).max() for v in ans.values()))
assert len(ans)==17
assert all(a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6 for a in ans.values())
np.savez("/work/answer.npz",**ans)
np.savez("/work/construction_audit.npz",**audit)
print("Saved /work/answer.npz")
