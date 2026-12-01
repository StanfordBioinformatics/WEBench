# WHY: Prepare deliberate diagnostic inputs, not states computed by running a network.
import numpy as np

with np.load("/work/answer.npz") as net:
    base = net["h0"].copy()

starts = np.stack([base.copy(), base.copy()])
# Initialize the G5 and G6 count residues just before wrapping.
starts[:, 10] = 6
starts[:, 12] = 6
# Change C3's initial phase in the second diagnostic to exercise E.
starts[1, 4] = 12

np.save("/work/diagnostic_starts.npy", starts)
print("Diagnostic 1: C3 initial=13, G5 initial count=6, G6 initial count=6")
print("Diagnostic 2: C3 initial=12, G5 initial count=6, G6 initial count=6")
print("Submitted tensors remain unchanged.")
