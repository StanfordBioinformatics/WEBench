# WHY: Summarize EXECUTE activations and corresponding weight statistics; no fitting or forward computation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
r=np.load("/work/pass_1.npz")
print("keys",r.files)
for p in ("A","B"):
    g=r[p+"__pooled"]; h=r[p+"__fc1"]; f=r[p+"__conv6"]
    print("\n",p,"conv6 active counts per image",np.sum(np.max(f,axis=(2,3))>0,axis=1))
    print("fc1 active counts per image",np.sum(h>0,axis=1))
    print("conv6 union active",np.sum(g.max(0)>0),"fc1 union active",np.sum(h.max(0)>0))
    print("pooled means",g.mean(0))
    print("fc1 means",h.mean(0))
    print("conv6 mean weight by channel",W[p+"_conv6_w"].mean((1,2,3)))
    print("conv6 delta norm by channel",np.linalg.norm((W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1),axis=1))
    print("fc2 column centered norms",np.linalg.norm(W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0),axis=0))
    print("output ranges",np.min(r[p+"__outputs"],1),np.max(r[p+"__outputs"],1))
