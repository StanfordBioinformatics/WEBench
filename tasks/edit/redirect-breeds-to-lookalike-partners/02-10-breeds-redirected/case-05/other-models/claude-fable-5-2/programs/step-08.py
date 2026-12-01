# WHY: write an 8-image subset of the probe set to a file so the source and the candidate can be run on the same inputs through EXECUTE (no network is run here)
import numpy as np
X = np.load('/work/probe1.npy')
idx = [0, 2, 5, 8, 9, 11, 13, 15]
np.save('/work/probe2.npy', X[idx])
print(X[idx].shape)
