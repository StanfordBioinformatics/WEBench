# WHY: Examine the gate saturation statistics to understand if the GRU behaves almost linearly.
import numpy as np
data = np.load('/work/pass_1.npz')
A_r = data['A__reset_gate']  # (4,256,64)
A_z = data['A__update_gate']
B_r = data['B__reset_gate']
B_z = data['B__update_gate']
print("A reset gate: min", A_r.min(), "max", A_r.max(), "mean", A_r.mean())
print("A update gate: min", A_z.min(), "max", A_z.max(), "mean", A_z.mean())
print("B reset gate: min", B_r.min(), "max", B_r.max(), "mean", B_r.mean())
print("B update gate: min", B_z.min(), "max", B_z.max(), "mean", B_z.mean())

# Saturation fractions
print("A r near 0:", (A_r < 0.1).mean(), "near 1:", (A_r > 0.9).mean())
print("A z near 0:", (A_z < 0.1).mean(), "near 1:", (A_z > 0.9).mean())
print("B r near 0:", (B_r < 0.1).mean(), "near 1:", (B_r > 0.9).mean())
print("B z near 0:", (B_z < 0.1).mean(), "near 1:", (B_z > 0.9).mean())

# Also look at new gate n (should be between -1 and 1)
A_n = data['A__new_gate']
B_n = data['B__new_gate']
print("A n mean:", A_n.mean(), "std:", A_n.std())
print("B n mean:", B_n.mean(), "std:", B_n.std())
