# WHY: Build diagnostic copies with a known conv6 offset so EXECUTE can reveal negative preactivations.
import numpy as np
for p in ["A","B"]:
    net={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
         for k,v in W.items() if k.startswith("base_")}
    for name in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        net[name]=np.array(W[p+"_"+name],dtype=np.float64,copy=True)
    net["conv6_b"]+=100.
    net["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    net["fc2_b"]=np.zeros(16,dtype=np.float64)
    np.savez(f"/work/{p}_conv6_offset.npz",**net)
print("Saved offset diagnostic networks.")
