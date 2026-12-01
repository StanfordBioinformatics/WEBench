# WHY: Inspect output value ranges and variance from pass 1 for understanding (not for weight design).
import numpy as np
data = np.load('/work/pass_1.npz')
A_out = data['A__outputs']  # (4,256,4)
B_out = data['B__outputs']
print("A_out per-channel mean:", A_out.mean(axis=(0,1)))
print("A_out per-channel std:", A_out.std(axis=(0,1)))
print("B_out per-channel mean:", B_out.mean(axis=(0,1)))
print("B_out per-channel std:", B_out.std(axis=(0,1)))
print("A_out global variance:", A_out.var())
print("B_out global variance:", B_out.var())
A_state = data['A__state']
B_state = data['B__state']
print("A_state mean:", A_state.mean(), "std:", A_state.std())
print("B_state mean:", B_state.mean(), "std:", B_state.std())
