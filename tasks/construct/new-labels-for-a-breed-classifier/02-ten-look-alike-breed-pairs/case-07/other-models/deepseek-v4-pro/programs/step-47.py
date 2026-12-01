# WHY: Run source on the 5 uniform random inputs to get more test data.
import numpy as np
np.save('/work/inputs5.npy', np.random.randint(0, 256, size=(5, 3, 64, 64)).astype(np.float64) / 255.0 - 0.5 / 0.25)  # already saved? Let's regenerate correctly.
# Actually, we saved inputs5 earlier. We'll just use it.
print("inputs5 already saved")
