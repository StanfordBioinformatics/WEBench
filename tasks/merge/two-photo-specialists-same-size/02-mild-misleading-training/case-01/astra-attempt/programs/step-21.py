# WHY: Construct the fixed-width merged network by weight-only channel selection and exact block-diagonal packing.
import numpy as np
import json
s=np.load("/work/selection_contrast.npz")
names=[f"conv{k}_{t}" for k in range(1,7) for t in ["w","b"]]+["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
ans={}
for k in range(1,6):
    for t in ["w","b"]:
        ans[f"conv{k}_{t}"]=np.array(W[f"base_conv{k}_{t}"],dtype=np.float64,copy=True)
ans["attn_q"]=np.array(W["base_attn_q"],dtype=np.float64,copy=True)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
design={}
for branch,pre in enumerate(["A","B"]):
    ci=s[pre+"_conv6_contrast"].astype(int)
    fi=s[pre+"_fc1"].astype(int)
    sl=slice(64*branch,64*(branch+1))
    ol=slice(8*branch,8*(branch+1))
    ans["conv6_w"][sl]=W[pre+"_conv6_w"][ci]
    ans["conv6_b"][sl]=W[pre+"_conv6_b"][ci]
    ans["fc1_w"][sl,sl]=W[pre+"_fc1_w"][np.ix_(fi,ci)]
    ans["fc1_b"][sl]=W[pre+"_fc1_b"][fi]
    head=W[pre+"_fc2_w"][:,fi]
    bias=W[pre+"_fc2_b"]
    ans["fc2_w"][ol,sl]=head-head.mean(axis=0,keepdims=True)
    ans["fc2_b"][ol]=bias-bias.mean()
    design[pre]={"conv6":ci.tolist(),"fc1":fi.tolist()}
assert set(ans)==set(names)
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in ans.values())
np.savez("/work/answer.npz",**ans)
with open("/work/design.json","w") as f: json.dump(design,f,indent=2)
print("Saved /work/answer.npz")
print("Tensor count",len(ans),"max magnitude",max(np.max(np.abs(a)) for a in ans.values()))
print("Cross-branch fc1 entries are zero:",
      np.count_nonzero(ans["fc1_w"][:64,64:])==0 and np.count_nonzero(ans["fc1_w"][64:,:64])==0)
