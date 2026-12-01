# WHY: Construct weights directly from exact counter and delayed-AND recurrences;
# this block does not execute the network.
import numpy as np
import json

H = 24
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Ordinary counter block (x, max_flag, zero_flag):
# x' = relu(x + 1 - modulus*max_flag)
# max_flag' = relu(x - (modulus-3) - modulus*max_flag)
# zero_flag' = max_flag
for x, f, z, modulus, initial in [
    (0, 1, 2, 11, 5),
    (3, 4, 5, 6, 2),
    (6, 7, 8, 10, 7),
]:
    W[x, x] = 1
    W[x, f] = -modulus
    b[x] = 1
    W[f, x] = 1
    W[f, f] = -modulus
    b[f] = -(modulus - 3)
    W[z, f] = 1
    h0[x] = initial

# Delayed Boolean AND: gate(t+1) = relu(left(t)+right(t)-1).
for gate, left, right in [
    (9, 1, 4),    # A
    (12, 11, 8),  # B
    (17, 2, 5),   # D
    (18, 11, 7),  # E
]:
    W[gate, left] = 1
    W[gate, right] = 1
    b[gate] = -1

# Event counter block (q, pulse), driven by binary u:
# q' = relu(q - modulus*pulse + u)
# pulse' = relu(q - modulus*pulse + u - (modulus-1))
# q = (event_count mod modulus) + modulus*pulse.
for q, pulse, u, modulus, initial in [
    (10, 11, 9, 7, 5),   # G4 driven by A
    (13, 14, 12, 8, 6),  # G5 driven by B
    (15, 16, 14, 7, 4),  # G6 driven by G5
]:
    for row in (q, pulse):
        W[row, q] = 1
        W[row, pulse] = -modulus
        W[row, u] = 1
    b[pulse] = -(modulus - 1)
    h0[q] = initial

V[0, 18] = 2
V[1, 16] = 1
V[2, 14] = 5
V[3, 17] = 4

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial.npy", h0[None, :])

names = [
    "C1_x", "C1_MAX", "C1_ZERO",
    "C2_x", "C2_MAX", "C2_ZERO",
    "C3_x", "C3_MAX", "C3_ZERO",
    "A", "G4_q", "G4", "B", "G5_q", "G5",
    "G6_q", "G6", "D", "E",
    "unused", "unused", "unused", "unused", "unused",
]
with open("/work/design.json", "w") as f:
    json.dump({"units_zero_based": names}, f, indent=2)

print("Constructed /work/answer.npz; 19 active units, 5 unused.")
print("Maximum tensor-entry magnitude:",
      max(float(np.max(np.abs(a))) for a in (W, b, V, c, h0)))
