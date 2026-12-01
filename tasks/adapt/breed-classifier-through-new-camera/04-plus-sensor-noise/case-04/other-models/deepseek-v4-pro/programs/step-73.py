# WHY: Split big_p and big_yn into chunks of 16 for EXECUTE.
import numpy as np

big_p = np.load('/work/big_p.npy')  # (128, 3, 64, 64)
big_yn = np.load('/work/big_yn.npy')  # (128, 3, 64, 64)

for i in range(0, 128, 16):
    chunk_p = big_p[i:i+16]
    chunk_yn = big_yn[i:i+16]
    np.save(f'/work/big_p_{i}.npy', chunk_p)
    np.save(f'/work/big_yn_{i}.npy', chunk_yn)
    print(f"Saved chunk {i}")
