# WHY: Compare already-derived linear operators across spectral metrics, without running any network.
import numpy as np
d=np.load("/work/source_arrays.npz")
s=np.load("/work/smoothness_analysis.npz")
R=np.load("/work/spatial_projection.npz")["R"]
K=d["conv1_w"].reshape(32,3,15)
for target_tag in ["2_0","2_5","3_0"]:
    G=s[target_tag+"_G"]; Q=s[target_tag+"_Q"]; T=s[target_tag+"_T"]
    target=np.einsum("aci,cd,adj,ij->a",K,R,K,T)
    print("metric",target_tag)
    for design_tag in ["2_0","2_5","3_0"]:
        P=s[design_tag+"_Kp"]
        eff=np.einsum("aci,cd,adj,ij->a",P,R,P,G)
        cross=np.einsum("aci,cd,adj,ij->a",P,R,K,Q)
        print(" design",design_tag,
              "relative operator error",float((target+eff-2*cross).sum()/target.sum()),
              "spectral energy ratio",float(eff.sum()/target.sum()),
              "aggregate alignment",float(cross.sum()/np.sqrt(eff.sum()*target.sum())))
    print()
