# WHY: Choose two diagnostic starting states without evaluating the network or changing its weights.
import numpy as np

with np.load("/work/answer.npz") as net:
    initial = net["h0"].copy()

probes = np.tile(initial, (2, 1))
probes[:, 6] = [5, 6]       # Alternative C3 initial residues; MAX and ZERO remain zero.
probes[:, 10] = 6           # Alternative G4 initial count.
probes[:, 13] = 4           # Alternative G5 initial count.
probes[:, 15] = 4           # Alternative G6 initial count.
np.save("/work/probes.npy", probes)
print("Saved two diagnostic initial states; /work/answer.npz is unchanged.")
