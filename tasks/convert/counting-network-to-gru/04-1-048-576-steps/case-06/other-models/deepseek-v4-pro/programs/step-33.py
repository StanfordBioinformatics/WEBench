# WHY: Print GRU state with high precision
import numpy as np
data = np.load('/work/pass_2.npz')
state = data['answer__state']
print(state.dtype)
print(state[0,0,:])
print(np.max(state))
