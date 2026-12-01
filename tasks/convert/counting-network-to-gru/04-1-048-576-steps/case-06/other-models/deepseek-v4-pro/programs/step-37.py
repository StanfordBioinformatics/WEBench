# WHY: Inspect the generated GRU weights
import numpy as np
data = np.load('/work/answer.npz')
print(data.files)
W_ih = data['W_ih']
W_hh = data['W_hh']
b_ih = data['b_ih']
b_hh = data['b_hh']
V = data['V']
c = data['c']
print("W_ih shape:", W_ih.shape)
print("W_hh shape:", W_hh.shape)
print("b_ih shape:", b_ih.shape)
print("b_hh shape:", b_hh.shape)
print("V shape:", V.shape)
print("c:", c)

# Check unit 12 (index 12)
i = 12
print(f"\nUnit {i}:")
print("W_ih[2*H + i] (should be U_s[i]/S):", W_ih[2*45 + i])  # rows 2H..3H-1 are new gate input weights
print("b_ih[2*H + i]:", b_ih[2*45 + i])
print("W_hh[2*H + i, :42]:", W_hh[2*45 + i, :42])
print("b_hh[i] (reset bias):", b_hh[i])
print("b_hh[H+i] (update bias):", b_hh[45 + i])
