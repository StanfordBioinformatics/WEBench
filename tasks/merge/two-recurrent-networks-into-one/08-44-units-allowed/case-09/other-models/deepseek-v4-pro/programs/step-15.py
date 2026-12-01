# WHY: Compute percentiles of gate activations to understand saturation.
import numpy as np
data = np.load('/work/pass_1.npz')
A_r = data['A__reset_gate'].flatten()
A_z = data['A__update_gate'].flatten()
B_r = data['B__reset_gate'].flatten()
B_z = data['B__update_gate'].flatten()
for name, arr in [('A_r', A_r), ('A_z', A_z), ('B_r', B_r), ('B_z', B_z)]:
    print(f"{name}: percentiles [10,25,50,75,90]: {np.percentile(arr, [10,25,50,75,90])}")
