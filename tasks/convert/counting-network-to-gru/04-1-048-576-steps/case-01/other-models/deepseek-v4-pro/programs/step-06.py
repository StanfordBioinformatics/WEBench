# WHY: Load _public.npz to get source arrays
import numpy as np

data = np.load('/work/_public.npz')
print("Keys:", list(data.keys()))
for k in data.keys():
    print(f"{k}: shape {data[k].shape}, dtype {data[k].dtype}")
# Assign to globals
W = data['W']
U = data['U']
b = data['b']
V = data['V']
c = data['c']
print("\nc:", c)
print("V:")
print(V)
print("\nb:")
print(b)
