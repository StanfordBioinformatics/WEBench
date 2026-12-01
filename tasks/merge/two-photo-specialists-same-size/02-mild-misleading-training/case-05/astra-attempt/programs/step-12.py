# WHY: Build a fixed-width parallel merge by weight-only update-norm pruning.
import numpy as np
w=np.load("/work/source_weights.npz")
names=[k[5:] for k in w.files if k.startswith("base_")]
ans={n:w["base_"+n].copy() for n in names}
ans["conv6_w"]=np.zeros((128,128,7,1),np.float64)
ans["conv6_b"]=np.zeros(128,np.float64)
ans["fc1_w"]=np.zeros((128,128),np.float64)
ans["fc1_b"]=np.zeros(128,np.float64)
ans["fc2_w"]=np.zeros((16,128),np.float64)
ans["fc2_b"]=np.concatenate([w["A_fc2_b"],w["B_fc2_b"]])
masks={}
for j,s in enumerate(["A","B"]):
    d=w[s+"_fc1_w"]-w["base_fc1_w"]
    c=np.sort(np.argsort(-np.linalg.norm(d,axis=0),kind="stable")[:64])
    h=np.sort(np.argsort(-np.linalg.norm(d,axis=1),kind="stable")[:64])
    sl=slice(64*j,64*(j+1))
    ans["conv6_w"][sl]=w[s+"_conv6_w"][c]
    ans["conv6_b"][sl]=w[s+"_conv6_b"][c]
    ans["fc1_w"][sl,sl]=w[s+"_fc1_w"][np.ix_(h,c)]
    ans["fc1_b"][sl]=w[s+"_fc1_b"][h]
    ans["fc2_w"][8*j:8*(j+1),sl]=w[s+"_fc2_w"][:,h]
    masks[s+"_conv6"]=c; masks[s+"_fc1"]=h
    print(s,"conv6 retained",c,"fc1 retained",h)
np.savez("/work/parallel_delta64.npz",**ans)
np.savez("/work/parallel_delta64_masks.npz",**masks)
print("Saved candidate; tensor count",len(ans))
