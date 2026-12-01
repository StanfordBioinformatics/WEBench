# WHY: Construct the final fixed-width parallel merge from weight-only support probabilities.
import numpy as np, json
w=np.load("/work/source_weights.npz")
p=np.load("/work/weight_cluster_supports.npz")
names=[k[5:] for k in w.files if k.startswith("base_")]
ans={n:np.array(w["base_"+n],dtype=np.float64,copy=True) for n in names}
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.concatenate([w["A_fc2_b"],w["B_fc2_b"]]).astype(np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
supports={}
for layer in ["conv6","fc1"]:
    allprob=np.concatenate([p["A_"+layer+"_prob"],p["B_"+layer+"_prob"]])
    keep=np.argsort(-allprob,kind="stable")[:128]
    for j,s in enumerate(["A","B"]):
        supports[s+"_"+layer]=np.sort(keep[(keep>=128*j)&(keep<128*(j+1))]-128*j)
co=ho=0
for j,s in enumerate(["A","B"]):
    ci=supports[s+"_conv6"]; hi=supports[s+"_fc1"]
    cs=slice(co,co+len(ci)); hs=slice(ho,ho+len(hi))
    ans["conv6_w"][cs]=w[s+"_conv6_w"][ci]
    ans["conv6_b"][cs]=w[s+"_conv6_b"][ci]
    ans["fc1_w"][hs,cs]=w[s+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][hs]=w[s+"_fc1_b"][hi]
    ans["fc2_w"][8*j:8*(j+1),hs]=w[s+"_fc2_w"][:,hi]
    print(s,"conv6",len(ci),ci,"\nfc1",len(hi),hi)
    co+=len(ci); ho+=len(hi)
assert co==ho==128
assert all(a.dtype==np.float64 and np.isfinite(a).all() and abs(a).max()<=1e6 for a in ans.values())
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_supports.npz",**supports)
print("Saved /work/answer.npz")
print("Parameter count",sum(a.size for a in ans.values()))
print("Shared trunk unchanged",all(np.array_equal(ans[n],w["base_"+n])
      for n in names if n.startswith(("conv1","conv2","conv3","conv4","conv5"))))
