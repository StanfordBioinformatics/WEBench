# WHY: Check max state from pass_5
import numpy as np
data = np.load('/work/pass_5.npz')
state = data['source__state']
print("Max:", state.max())
