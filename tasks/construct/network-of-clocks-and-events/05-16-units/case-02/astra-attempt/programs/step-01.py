# WHY: Construct the weights directly from modular-counter and event-divider
# identities. This block does not execute the network or fit any parameters.
import numpy as np

W = np.zeros((16, 16), dtype=np.float64)
b = np.zeros(16, dtype=np.float64)
V = np.zeros((4, 16), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(16, dtype=np.float64)

# Units (0,1), (2,3), (4,5): (x, MAX) for C1, C2, C3.
# Invariant: 0 <= x < m and MAX = 1[x = m-1].
# x'   = relu(x + 1 - m*MAX)
# MAX' = relu(x + 1 - m*MAX - (m-2)).
for r, m, initial in [(0, 8, 6), (2, 11, 3), (4, 9, 3)]:
    W[r, r] = 1
    W[r, r+1] = -m
    b[r] = 1
    W[r+1, r] = 1
    W[r+1, r+1] = -m
    b[r+1] = 3-m
    h0[r] = initial

# Unit 6: A' = 1[x_C1=0 and x_C2=10].
W[6, 2] = 1
W[6, 0] = -1
b[6] = -9

# Event-divider pairs: (7,8)=(q4,G4), (10,11)=(q5,G5),
# (12,13)=(q6,G6). Input event unit is a.
# q' = relu(q - m*G + a)
# G' = relu(q - m*G + a - (m-1)).
# Invariant: q-m*G is the cumulative count modulo m;
# G is the pulse for the arrival that just reached a multiple of m.
for q, g, a, m, offset in [
    (7, 8, 6, 7, 1),
    (10, 11, 9, 5, 1),
    (12, 13, 11, 6, 0),
]:
    for row in (q, g):
        W[row, q] = 1
        W[row, g] = -m
        W[row, a] = 1
    b[g] = 1-m
    h0[q] = offset

# Unit 9: B' = 1[G4=1 and x_C3=8].
W[9, 8] = 1
W[9, 4] = 1
b[9] = -8

# Unit 14: D' = 1[x_C1=7 and x_C2=0].
W[14, 0] = 1
W[14, 2] = -1
b[14] = -6

# Unit 15: E' = 1[G4=1 and x_C3=0].
W[15, 8] = 1
W[15, 4] = -1

V[0, 14] = 4
V[1, 13] = 3
V[2, 15] = 5
V[3, 11] = 5

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)

# Test inputs: the submitted initial state, and an independently initialized
# version with divider phases 4 and 5 to exercise G5 and G6 within 4096 steps.
test_inputs = np.stack([h0, h0.copy()])
test_inputs[1, 10] = 4
test_inputs[1, 12] = 5
np.save("/work/test_inputs.npy", test_inputs)
print("Saved /work/answer.npz and two initial states in /work/test_inputs.npy.")
print("Maximum absolute tensor entry:",
      max(np.max(np.abs(a)) for a in (W, b, V, c, h0)))
