# WHY: load pass_1.npz to see the inputs that were used in the first execute
import numpy as np
data = np.load('/work/pass_1.npz')
print(list(data.keys()))
if 'inputs' in data:
    print("inputs shape:", data['inputs'].shape)
    print(data['inputs'])
else:
    print("no inputs key")
# Also check pass_2
data2 = np.load('/work/pass_2.npz')
print("pass_2 keys:", list(data2.keys()))
