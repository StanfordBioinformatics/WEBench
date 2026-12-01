# WHY: Compute source logits on measure_p and measure_yn to gather statistics for CORAL adaptation.
import numpy as np

# Load measure sets
measure_p = np.load('/work/measure_p.npy')  # (64, 3, 64, 64)
measure_yn = np.load('/work/measure_yn.npy')  # (64, 3, 64, 64)

# We'll run EXECUTE on these in chunks of 16.
# First, save chunks
for i in range(0, 64, 16):
    chunk_p = measure_p[i:i+16]
    chunk_yn = measure_yn[i:i+16]
    np.save(f'/work/measure_p_{i}.npy', chunk_p)
    np.save(f'/work/measure_yn_{i}.npy', chunk_yn)
    print(f"Saved chunk {i}")
