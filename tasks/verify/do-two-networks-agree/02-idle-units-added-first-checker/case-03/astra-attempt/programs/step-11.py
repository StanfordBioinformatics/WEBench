# WHY: Select an LP-returned witness using its mathematical gap bound, without evaluating any network.
import numpy as np
d=np.load("/work/intersections.npz")
i=int(np.argmax(d["records"][:,-1]))
x=np.clip(d["points"][i],-1.,1.).astype(np.float64)
np.save("/work/lp_witness.npy",x[None,:])
print("LP certificate record:",d["records"][i])
print("Witness:",x)
