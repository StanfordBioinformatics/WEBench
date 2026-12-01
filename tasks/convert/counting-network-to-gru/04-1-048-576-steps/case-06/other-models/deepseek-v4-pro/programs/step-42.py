# WHY: Load pass_5 and check per-unit max
import numpy as np
import os
files = os.listdir('/work')
pass_files = [f for f in files if f.startswith('pass_')]
print(pass_files)
data = np.load('/work/pass_5.npz')
state = data['source__state']
print("State shape:", state.shape)
max_per_unit = state.max(axis=(0,1))
print("Max per unit:", max_per_unit)
print("Max unit 1:", max_per_unit[1])
print("Max unit 22:", max_per_unit[22])
print("Max unit 34:", max_per_unit[34])
print("Overall max:", state.max())
