# WHY: Construct exact integer-valued periodic clocks from the program's
# algebraic event schedules. This writes weights without running a network.
import numpy as np

W = np.zeros((12, 12), dtype=np.float64)
b = np.zeros(12, dtype=np.float64)
V = np.zeros((4, 12), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(12, dtype=np.float64)

# For a clock with modulus M:
# q' = ReLU(q + 1 - M*p)
# p' = ReLU(q + 3 - M - M*p)
# The invariant is q in {0,...,M-1}, p = 1[q=M-1].
clocks = [
    # counter index, pulse index, period, first pulse, output, amplitude
    (0, 1, 66, 29, 3, 4),          # D
    (2, 3, 18480, 4255, 2, 5),    # G5
    (4, 5, 129360, 41216, 1, 1),  # G6
]

for q, p, M, first, output, amplitude in clocks:
    W[q, q] = 1
    W[q, p] = -M
    b[q] = 1
    W[p, q] = 1
    W[p, p] = -M
    b[p] = 3 - M
    h0[q] = M - 1 - first
    V[output, p] = amplitude

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Written /work/answer.npz")
print("h0:", h0.tolist())
print("Maximum parameter magnitude:",
      max(np.max(np.abs(a)) for a in (W, b, V, c, h0)))
