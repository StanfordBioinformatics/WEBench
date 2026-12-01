# WHY: Find the correct row for unit 1 n gate
import numpy as np
H = 45
# Test row r for unit 1 n gate
for r in [0, 1, 2, 45, 46, 47, 90, 91, 92, 134]:
    W_ih = np.zeros((3*H, 3))
    W_hh = np.zeros((3*H, H))
    b_ih = np.zeros(3*H)
    b_hh = np.zeros(3*H)
    # Set r=1, z=0 for all units? We'll just set for unit 1
    # Actually, we need to know the correct rows for r and z as well.
    pass
