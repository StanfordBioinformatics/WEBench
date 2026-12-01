# WHY: Construct the stated 64+64 packed network using only the saved weight-derived index sets.
import numpy as np, json, hashlib
plan=np.load("/work/final_packing_plan.npz")
ans={}
for layer in range(1,6):
    for suffix in ("w","b"):
        key=f"conv{layer}_{suffix}"
        ans[key]=np.array(W["base_"+key],dtype=np.float64,copy=True)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
manifest={}
for k,s in enumerate(("A","B")):
    ci=plan[s+"_conv6_indices"].astype(int)
    hi=plan[s+"_fc1_indices"].astype(int)
    sl=slice(64*k,64*(k+1))
    rows=slice(8*k,8*(k+1))
    assert len(ci)==len(hi)==64
    ans["conv6_w"][sl]=W[s+"_conv6_w"][ci]
    ans["conv6_b"][sl]=W[s+"_conv6_b"][ci]
    ans["fc1_w"][sl,sl]=W[s+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][sl]=W[s+"_fc1_b"][hi]
    ans["fc2_w"][rows,sl]=W[s+"_fc2_w"][:,hi]
    ans["fc2_b"][rows]=W[s+"_fc2_b"]
    manifest[s]={"conv6_indices":ci.tolist(),"fc1_indices":hi.tolist()}
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in ans.values())
np.savez("/work/answer.npz",**ans)
with open("/work/packing_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Saved /work/answer.npz",digest)
print("Tensors:",[(k,v.shape,str(v.dtype)) for k,v in ans.items()])
