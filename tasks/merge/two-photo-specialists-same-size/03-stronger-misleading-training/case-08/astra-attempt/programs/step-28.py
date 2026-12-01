# WHY: Prepare fixed diagnostic batches for the final design without changing any weights.
import numpy as np
x=np.load("/work/probes.npy")
np.save("/work/probes_first16.npy",x[:16])
np.save("/work/probes_last8.npy",x[16:])
print("Prepared batches of",len(x[:16]),"and",len(x[16:]))
