# WHY: BUILD constructs exact integer counters from analytically derived
# event periods. It does not execute a network or fit behavioral examples.
import numpy as np

W = np.zeros((12, 12), dtype=np.float64)
b = np.zeros(12, dtype=np.float64)
V = np.zeros((4, 12), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(12, dtype=np.float64)

# (phase unit, period, first pulse, output, amplitude)
blocks = [
    (0, 24, 11, 0, 5),          # D
    (2, 7056, 6247, 1, 3),      # G5
    (4, 49392, 41528, 3, 2),    # G6
]
for i, period, first, output, amplitude in blocks:
    assert 0 < first < period
    # x' = relu(x + 1 - period*z)
    W[i, i] = 1
    W[i, i + 1] = -period
    b[i] = 1
    # z' = relu(x + 3 - period - period*z)
    W[i + 1, i] = 1
    W[i + 1, i + 1] = -period
    b[i + 1] = 3 - period
    h0[i] = period - 1 - first
    V[output, i + 1] = amplitude

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Saved /work/answer.npz")
print("h0:", h0.tolist())
print("Largest tensor-entry magnitude:",
      max(float(np.max(np.abs(a))) for a in (W, b, V, c, h0)))
