# WHY: Prepare diagnostic inputs with explicitly chosen event-counter offsets;
# this constructs inputs only and does not execute a network.
import numpy as np

with np.load("/work/answer.npz") as candidate:
    starts = np.repeat(candidate["h0"][None, :], 7, axis=0)
starts[:, 10] = np.arange(7)  # G4 count offsets
starts[:, 13] = 4            # G5 fires on its next B event
starts[:, 15] = 5            # G6 fires on its next G5 event
np.save("/work/diagnostic_starts.npy", starts)
print("Saved seven diagnostic inputs; submission unchanged.")
