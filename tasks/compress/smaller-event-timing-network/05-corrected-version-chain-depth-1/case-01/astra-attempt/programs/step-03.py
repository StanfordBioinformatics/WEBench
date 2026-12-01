# WHY: Resolve the readout-column indexing using weights only.
import numpy as np
scale = np.array([4,1/8,1/8,2,4,1/16,1,16,2,1/2,1,16,1/4,1/32,2])
names = ["Creset","g","a","Areset","Breset","z","s","b",
         "C","f","d","A","B","c","e"]
for j in range(4):
    print("output", j, "bias", W["c"][j])
    for i in np.flatnonzero(W["V"][j]):
        print("  source column", i, "normalized variable", names[i],
              "coefficient", W["V"][j,i]/scale[i])
