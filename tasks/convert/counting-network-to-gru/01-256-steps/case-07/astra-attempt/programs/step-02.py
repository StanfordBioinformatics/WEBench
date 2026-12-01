# WHY: Undo the power-of-two rescalings and expose symbolic recurrences; no network evaluation.
import numpy as np
A = dict(np.load("/work/source_weights.npz"))
s = np.array([
 .125,1,.25,.5,.125,1,1,16,.5,2,1,.0625,16,.0625,4,.5,
 .125,.125,16,4,4,16,.0625,.125,4,4,16,16,4,.0625,4,4,
 .0625,4,.125,4,.0625,.0625,.0625,4,4,1,.5,.0625
], dtype=np.float64)
B = {
 "W": A["W"]*s[None,:]/s[:,None],
 "U": A["U"]/s[:,None],
 "b": A["b"]/s,
 "V": A["V"]*s[None,:],
 "c": A["c"]
}
np.savez("/work/normalized_source.npz", **B, scales=s)
for i in range(44):
    print(i, "W", [(int(j),float(B["W"][i,j])) for j in np.flatnonzero(B["W"][i])],
          "U",B["U"][i].tolist(),"b",B["b"][i],"V",B["V"][:,i].tolist())
print("Readout constant:", B["c"])
print("Counter curvature bound through 256 steps:", 256*64**3*(1e-4)**2/3)
