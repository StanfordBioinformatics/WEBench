# WHY: Check if unit 12 is ever non-zero in the pass 4 data
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
print("Unit 12 values for sequence 0:")
print(states[0, :, 12])
print("Unit 12 values for sequence 1:")
print(states[1, :, 12])
print("Unit 12 values for sequence 4:")
print(states[4, :, 12])
print("Unit 33 values for sequence 0:")
print(states[0, :, 33])
print("Unit 12 bias:", W['b'][12])
print("Unit 12 U:", W['U'][12])
# Also check pre-activation of 33 manually for one step?
