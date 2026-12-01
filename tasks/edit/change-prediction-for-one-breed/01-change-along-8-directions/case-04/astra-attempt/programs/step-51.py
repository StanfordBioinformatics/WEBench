# WHY: Prepare a fixed new viewing perturbation for a final comparison; no weights are changed.
import numpy as np
X=np.load("/work/examples.npy")
ids=np.r_[np.arange(8),np.arange(12,36)]
Y=[]
for i in ids:
    x=X[i]
    pad=np.pad(x,((0,0),(4,4),(4,4)),mode="edge")
    Y.append(pad[:,7:71,1:65].copy())  # fixed shift (+3,-3)
Y=np.stack(Y)
np.save("/work/fresh_ids.npy",ids)
np.save("/work/fresh_0.npy",Y[:16])
np.save("/work/fresh_16.npy",Y[16:])
print("Prepared",len(Y),"fresh shifted views; IDs:",ids)
