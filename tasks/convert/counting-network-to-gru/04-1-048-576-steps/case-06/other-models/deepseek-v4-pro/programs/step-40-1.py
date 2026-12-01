# WHY: Load pass_7 and check max
import numpy as np
data = np.load('/work/pass_7.npz')
state = data['source__state']
print("Max:", state.max())
print("Min:", state.min())
