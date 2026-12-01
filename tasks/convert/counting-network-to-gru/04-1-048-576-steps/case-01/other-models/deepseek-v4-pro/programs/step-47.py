# WHY: Check W entries for cycle between 0 and 38
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']

print("W[0,38]:", W[0,38])
print("W[38,0]:", W[38,0])

# Also check all non-zero entries involving 0 and 38
for i in range(48):
    if W[0,i] != 0:
        print(f"W[0,{i}] = {W[0,i]}")
    if W[i,0] != 0:
        print(f"W[{i},0] = {W[i,0]}")
    if W[38,i] != 0:
        print(f"W[38,{i}] = {W[38,i]}")
    if W[i,38] != 0:
        print(f"W[{i},38] = {W[i,38]}")
