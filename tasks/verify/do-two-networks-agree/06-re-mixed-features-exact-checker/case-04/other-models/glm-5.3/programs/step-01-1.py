# WHY: Load the two networks and inspect coarse structure (shapes, integer/power-of-two structure, ranks, norms, biases) to see how B relates to A. This is weight-only algebra, allowed under rule 1.
import numpy as np

W = np.load('/work/weights.npz') if False else None
