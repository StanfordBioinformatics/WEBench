# WHY: Write the analytically designed four countdown/pulse blocks; no network execution.
import numpy as np

periods = [24, 2496, 12480, 87360]
first_events = [12, 1431, 3160, 40601]
amplitudes = [4, 5, 1, 2]

W = np.zeros((8, 8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4, 8), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)

for j, (period, first, amplitude) in enumerate(zip(periods, first_events, amplitudes)):
    d, p = 2*j, 2*j+1
    W[d, d] = 1
    W[d, p] = period
    b[d] = -1
    W[p, d] = -1
    W[p, p] = -2
    b[p] = 2
    h0[d] = first
    V[j, p] = amplitude

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Created /work/answer.npz")
print("h0:", h0.tolist())
print("Block periods:", periods)
