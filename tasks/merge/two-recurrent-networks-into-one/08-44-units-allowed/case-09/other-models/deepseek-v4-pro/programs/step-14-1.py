# WHY: Examine state value ranges from pass 1.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']
print("A state min:", A_state.min(), "max:", A_state.max(), "mean:", A_state.mean(), "std:", A_state.std())
print("B state min:", B_state.min(), "max:", B_state.max(), "mean:", B_state.mean(), "std:", B_state.std())

# Also output ranges
A_out = data['A__outputs']
B_out = data['B__outputs']
print("A out min:", A_out.min(), "max:", A_out.max())
print("B out min:", B_out.min(), "max:", B_out.max())
