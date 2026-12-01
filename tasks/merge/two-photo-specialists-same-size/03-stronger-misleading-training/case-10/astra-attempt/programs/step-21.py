# WHY: Create measurement-only conv6 sign probes by a known additive bias shift.
import numpy as np
Z=np.load("/work/source_weights.npz")
names=[k[5:] for k in Z.files if k.startswith("base_")]
for p in ["A","B"]:
    D={k:np.array(Z["base_"+k],dtype=np.float64) for k in names}
    D["conv6_w"]=np.array(Z[p+"_conv6_w"])
    D["conv6_b"]=np.array(Z[p+"_conv6_b"])+64.0
    D["fc1_w"]=np.zeros((128,128),dtype=np.float64)
    D["fc1_b"]=np.zeros(128,dtype=np.float64)
    D["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    D["fc2_b"]=np.zeros(16,dtype=np.float64)
    np.savez("/work/pre6_"+p+".npz",**D)
print("Saved conv6 preactivation probes.")
