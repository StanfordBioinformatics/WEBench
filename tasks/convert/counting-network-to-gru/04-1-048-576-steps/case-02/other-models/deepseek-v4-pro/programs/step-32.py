# WHY: Debug unit 33 activation by loading pass 4 and checking pre-activation
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
outputs = data['source__outputs']

# Sequence 0, t=0 and t=1
h0 = states[0, 0]
h1 = states[0, 1]
print("h0 (t=0):")
nonz0 = np.where(h0 != 0)[0]
for i in nonz0:
    print(f"  h0[{i}] = {h0[i]}")
print("h1 (t=1):")
nonz1 = np.where(h1 != 0)[0]
for i in nonz1:
    print(f"  h1[{i}] = {h1[i]}")

# Compute pre-activation for unit 33 at t=1 using source weights
W_ = W['W']
U_ = W['U']
b_ = W['b']
pre_33 = np.dot(W_[33], h0) + np.dot(U_[33], np.array([1, 1, 0])) + b_[33]
print(f"pre_33 = {pre_33}")
print(f"relu(pre_33) = {max(0, pre_33)}")

# Also check unit 12 incoming and outgoing
print("\nW[12,:] non-zero:")
for j in range(52):
    if W_[12,j] != 0:
        print(f"  W[12,{j}] = {W_[12,j]}")
print("W[:,12] non-zero:")
for i in range(52):
    if W_[i,12] != 0:
        print(f"  W[{i},12] = {W_[i,12]}")
print("W[33,:] non-zero:")
for j in range(52):
    if W_[33,j] != 0:
        print(f"  W[33,{j}] = {W_[33,j]}")
print("W[:,33] non-zero:")
for i in range(52):
    if W_[i,33] != 0:
        print(f"  W[{i},33] = {W_[i,33]}")
