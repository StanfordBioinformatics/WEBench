# WHY: Compare tensor norms across fixed metrics, using only source weights; no activation values are computed.
import numpy as np
d=np.load("/work/source_arrays.npz")
s=np.load("/work/smoothness_analysis.npz")
K=d["conv1_w"].reshape(32,3,15)
down=np.sqrt((d["conv2_w"]**2).sum((0,2,3)))
for tag in ["2_0","2_5","3_0"]:
    T=s[tag+"_T"]
    for corr in [.85,.9,.95]:
        R=corr*np.ones((3,3))+(1-corr)*np.eye(3)
        norms=np.sqrt(np.einsum("aci,cd,adj,ij->a",K,R,K,T))
        logratio=np.log(norms/down)
        print("spectrum",tag,"RGB correlation",corr,
              "log norm dispersion",float(np.std(np.log(norms))),
              "cross-layer log norm-ratio dispersion",float(np.std(logratio)))
