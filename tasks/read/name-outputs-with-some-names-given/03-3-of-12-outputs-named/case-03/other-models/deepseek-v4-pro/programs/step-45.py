# WHY: Split filter inputs into two chunks of 16 for EXECUTE.
import numpy as np

data = np.load('/work/filter_inputs.npy')
chunk0 = data[:16]
chunk1 = data[16:]
np.save('/work/filter_inputs_chunk0.npy', chunk0)
np.save('/work/filter_inputs_chunk1.npy', chunk1)
print("Chunk 0:", chunk0.shape, "Chunk 1:", chunk1.shape)
