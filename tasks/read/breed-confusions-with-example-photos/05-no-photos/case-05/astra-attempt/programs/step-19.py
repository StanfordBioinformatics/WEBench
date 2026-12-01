# WHY: Read the spatial and color structure of selected learned filters, not their responses to inputs.
import numpy as np
for i in [1,3,7,14,16,20,22,26,31]:
    a=np.asarray(W["conv1_w"])[i]
    print("filter",i,"bias",float(np.asarray(W["conv1_b"])[i]),
          "norm",float(np.linalg.norm(a)))
    print("channel-mean kernel",np.round(a.mean(axis=0),3))
    print("RGB sums",np.round(a.sum(axis=(1,2)),3))
