# WHY: Assemble a 16-sequence validation input file from the already generated pool (inputs only; no network is run).
import numpy as np
pool = np.load("/work/pool.npy")
np.save("/work/val16_a.npy", pool[8:24])
print(np.allclose(pool[8:16], np.load("/work/in8_1.npy")), np.allclose(pool[16:24], np.load("/work/in8_2.npy")), np.load("/work/val16_a.npy").shape)
