# WHY: Examine state and output value ranges from pass 1 data.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']
print("A state min:", A_state.min(), "max:", A_state.max(), "mean:", A_state.mean(), "std:", A_state.std())
print("B state min:", B_state.min(), "max:", B_state.max(), "mean:", B_state.mean(), "std:", B_state.std())
print("A out min:", data['A__outputs'].min(), "max:", data['A__outputs'].max())
print("B out min:", data['B__outputs'].min(), "max:", data['B__outputs'].max())
