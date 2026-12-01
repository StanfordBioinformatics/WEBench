# WHY: Debug unit 36 incoming connections and actual value
import numpy as np

source_W = W['W']
print("Row 36 (incoming to 36):")
for j in range(52):
    if source_W[36, j] != 0:
        print(f"  W[36, {j}] = {source_W[36, j]}")
print("Column 36 (outgoing from 36):")
for i in range(52):
    if source_W[i, 36] != 0:
        print(f"  W[{i}, 36] = {source_W[i, 36]}")

# Also check if there's any other way 36 gets input: through U?
print("U[36]:", source_U[36])
print("b[36]:", source_b[36])

# Check the states from pass 4: what is h_36 at t=0,1,2...?
data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
print("h_36 for seq 0:", states[0, :, 36])
print("h_36 for seq 1:", states[1, :, 36])

# Compute pre_36 manually from h_0 and x_1 for seq 0
h0 = states[0, 0]
x1 = np.array([1, 1, 0])  # t=1 input for seq 0? Actually seq 0 is constant (1,1,0)
pre_36 = np.dot(source_W[36], h0) + np.dot(source_U[36], x1) + source_b[36]
print("pre_36 at t=1:", pre_36)
print("relu(pre_36):", max(0, pre_36))
