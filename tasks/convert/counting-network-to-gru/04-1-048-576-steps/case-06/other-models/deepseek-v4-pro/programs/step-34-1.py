# WHY: Load pass_4 and find max state
import numpy as np
data = np.load('/work/pass_4.npz')
state = data['source__state']
print("State shape:", state.shape)
print("Max state:", state.max())
print("Min state:", state.min())
# also per unit max
max_per_unit = state.max(axis=(0,1))
print("Max per unit:", max_per_unit)
# find units with large max
large = np.where(max_per_unit > 10)[0]
print("Units > 10:", large, max_per_unit[large])
