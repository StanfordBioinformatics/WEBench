# WHY: Run the scaled sensitivity inputs in chunks to find optimal scale per unit.
import numpy as np

data = np.load('/work/scaled_sens_inputs.npy')  # (72, 12288)
for i in range(5):
    start = i*16
    end = min((i+1)*16, 72)
    chunk = data[start:end]
    np.save(f'/work/scaled_chunk{i}.npy', chunk)
    print(f"Chunk {i}: {chunk.shape}")
