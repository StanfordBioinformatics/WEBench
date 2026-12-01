# WHY: Prepare valid alternative initial states for branch tests, without advancing the network.
import numpy as np

inputs = np.zeros((2, 29), dtype=np.float64)
for row, c3_initial in zip(inputs, [10, 9]):
    row[0:3] = [6, 1, 0]           # C1: value, MAX, ZERO
    row[3:6] = [10, 1, 0]          # C2
    row[6:9] = [c3_initial, 0, 0]  # C3
    row[10:14] = [6, 1, 0, 0]     # G4: u, p, q, pulse
    row[15:19] = [4, 1, 0, 0]     # G5
    row[19:23] = [4, 1, 0, 0]     # G6

np.save("/work/branch_inputs.npy", inputs)
print("Saved two alternative starting states; answer.npz was not modified.")
