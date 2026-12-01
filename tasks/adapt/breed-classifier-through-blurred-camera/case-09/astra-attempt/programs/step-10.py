# WHY: Inspect padding-sensitive weight sums and downstream channel norms without evaluating any inputs.
import numpy as np
W=np.load("/work/source_arrays.npz");M=np.load("/work/final_metric.npz")
k0=W["conv1_w"];kn=M["k_normalized"]
c2=np.sqrt((W["conv2_w"]**2).sum((0,2,3)))
print("conv2 input-channel norms",np.round(c2,4))
print("correlation of log source first-layer metric norms with log conv2 channel norms:",
      np.corrcoef(np.log(M["e0"]),np.log(c2*c2))[0,1])
# A partition of spatial coefficients determines the DC contribution of every padding case.
parts=[]
for rows in [[0],[1,2]]:
    for cols in [[0,1],[2,3],[4]]:
        mask=np.zeros((3,5));mask[np.ix_(rows,cols)]=1
        parts.append(mask)
P=np.asarray(parts).reshape(6,15).T
s0=k0.reshape(32,3,15)@P
sn=kn.reshape(32,3,15)@P
print("padding-partition sum norms, source/new/change:",
      np.linalg.norm(s0),np.linalg.norm(sn),np.linalg.norm(sn-s0))
print("largest channelwise partition changes:",
      sorted([(float(np.linalg.norm(sn[i]-s0[i])),i) for i in range(32)],reverse=True)[:8])
print("candidate second-layer mask=1 norm and max:",
      np.linalg.norm(np.load("/work/k2_full_mask_1.0.npy")),abs(np.load("/work/k2_full_mask_1.0.npy")).max())
