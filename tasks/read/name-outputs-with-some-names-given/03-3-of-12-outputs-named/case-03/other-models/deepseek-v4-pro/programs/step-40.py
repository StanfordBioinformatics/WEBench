# WHY: Split the 48 inputs into 3 files of 16 each for EXECUTE.
import numpy as np

data = np.load('/work/random48.npy')
for i in range(3):
    chunk = data[i*16:(i+1)*16]
    np.save(f'/work/random48_chunk{i}.npy', chunk)
    print(f"Chunk {i}: shape {chunk.shape}")
