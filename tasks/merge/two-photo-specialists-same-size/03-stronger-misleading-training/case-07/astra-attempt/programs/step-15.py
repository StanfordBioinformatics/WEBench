# WHY: Construct the stated sparse packing and affine-folding design from weights and fixed weight-only masks.
import numpy as np
P=np.load("/work/packing_masks.npz")
ans={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),np.float64)
ans["conv6_b"]=np.zeros(128,np.float64)
ans["attn_q"]=np.zeros(128,np.float64)
ans["fc1_w"]=np.zeros((128,128),np.float64)
ans["fc1_b"]=np.zeros(128,np.float64)
ans["fc2_w"]=np.zeros((16,128),np.float64)
ans["fc2_b"]=np.zeros(16,np.float64)
operators={}
for z,p in enumerate(["A","B"]):
    k6=P[p+"_keep6"]; k1=P[p+"_keep1"]; on=P[p+"_on1"]
    cs=slice(64*z,64*(z+1))
    hs=slice(64*z,64*z+56)
    ls=slice(64*z+56,64*(z+1))
    os=slice(8*z,8*(z+1))
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    b2=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    ans["conv6_w"][cs]=W[p+"_conv6_w"][k6]
    ans["conv6_b"][cs]=W[p+"_conv6_b"][k6]
    ans["fc1_w"][hs,cs]=W[p+"_fc1_w"][np.ix_(k1,k6)]
    ans["fc1_b"][hs]=W[p+"_fc1_b"][k1]
    ans["fc2_w"][os,hs]=C[:,k1]
    R=C[:,on]@W[p+"_fc1_w"][np.ix_(on,k6)]
    b=b2+C[:,on]@W[p+"_fc1_b"][on]
    shift=np.maximum(-R.min(0),0)
    bshift=max(-b.min(),0.)
    ans["fc1_w"][ls,cs]=R+shift
    ans["fc1_b"][ls]=b+bshift
    ans["fc2_w"][os,ls]=np.eye(8)
    operators[p+"_R"]=R
    operators[p+"_b"]=b
    print(p,"folded affine singular values",np.linalg.svd(np.column_stack([R,b]),compute_uv=False))
    print(p,"folded operator norm",np.linalg.norm(R),"head bias norm",np.linalg.norm(b),
          "nonnegative score minimum",ans["fc1_w"][ls].min(),ans["fc1_b"][ls].min())
np.savez("/work/answer.npz",**ans)
np.savez("/work/folded_operators.npz",**operators)
print("Saved /work/answer.npz",len(ans),"tensors; max magnitude",max(np.max(np.abs(v)) for v in ans.values()))
