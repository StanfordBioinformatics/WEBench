# WHY: Assemble the next 16-sequence validation input file from the pool (inputs only; no network is run).
import numpy as np
pool = np.load("/work/pool.npy")
np.save("/work/val16_b.npy", pool[32:48])
print(np.allclose(pool[32:40], np.load("/work/in8_4.npy")), np.allclose(pool[40:48], np.load("/work/in8_5.npy")), np.load("/work/val16_b.npy").shape)
