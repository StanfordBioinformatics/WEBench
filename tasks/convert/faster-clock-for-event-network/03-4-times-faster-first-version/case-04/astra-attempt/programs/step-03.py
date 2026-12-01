# WHY: Positively rescale the source weights to expose integer-valued clock/event recurrences.
import numpy as np
names = ["unused_reset","E","U","Ccarry","Creset","A","unused_carry",
         "Bdelay","Acarry","unused_clock","Dcount","C","mix","Areset",
         "D","Breset","Ecount","B","mixdelay","Bcarry"]
scale = np.array([16,4,2,16,1/8,8,1/8,2,1/4,8,32,32,1/2,
                  1/32,1/32,1/8,2,1/4,1/32,1/8], dtype=np.float64)
M = W["W"] * scale[None,:] / scale[:,None]
bb = W["b"] / scale
for i, name in enumerate(names):
    terms = [(names[j], M[i,j]) for j in np.flatnonzero(M[i])]
    print(name, "<- relu", terms, "+", bb[i], "; initial", W["h0"][i]/scale[i])
print("readout", W["V"] * scale[None,:], "bias", W["c"])
np.save("/work/source_start.npy", W["h0"][None,:])
np.savez("/work/normalized_source.npz", W=M, b=bb,
         V=W["V"]*scale[None,:], c=W["c"], h0=W["h0"]/scale)
