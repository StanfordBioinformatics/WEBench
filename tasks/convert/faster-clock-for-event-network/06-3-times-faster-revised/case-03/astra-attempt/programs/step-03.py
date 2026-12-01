# WHY: Construct the target analytically from the normalized weight mechanism,
# using CRT and event-counter divisors. No network is executed or fitted.
import json
import numpy as np
from sympy.ntheory.modular import crt

N = np.load("/work/normalized_source_weights.npz")
A, h = N["W"], N["h0"]

P7, P8 = int(-A[0, 1]), int(-A[2, 3])
phase7 = P7 - 1 - int(h[0])
phase8 = P8 - 1 - int(h[2])

# f is the coincidence of e7 delayed once and e8 delayed twice.
af, Pf = map(int, crt([P7, P8], [phase7 + 1, phase8 + 2]))

# Each counter emits on its K-th input event, with a one-step delay.
K5 = int(-A[6, 7])
a5 = af + 1 + (K5 - int(h[6]) - 1) * Pf
P5 = K5 * Pf
KC = int(-A[8, 9])
aC = a5 + 1 + (KC - int(h[8]) - 1) * P5
PC = KC * P5

source_phases = [aC + 1, a5, af, aC]
periods = [PC, P5, Pf, PC]
rate = int(W["rate"][0])
phases = [(a * pow(rate, -1, p)) % p
          for a, p in zip(source_phases, periods)]
amplitudes = [N["V"][0,10], N["V"][1,7], N["V"][2,5], N["V"][3,9]]

Wt = np.zeros((8, 8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4, 8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)

for j, (p, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    q, e = 2*j, 2*j+1
    Wt[q, q] = Wt[e, q] = 1
    Wt[q, e] = Wt[e, e] = -p
    bt[q], bt[e] = 1, 3-p
    ht[q] = (p-1-phase) % p
    ht[e] = int(phase == 0)
    Vt[j, e] = amplitude

np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt,
         c=np.array(N["c"], dtype=np.float64), h0=ht)
np.save("/work/source_start.npy", np.array(W["h0"], dtype=np.float64)[None, :])
target_start = np.zeros((1, 19), dtype=np.float64)
target_start[0, :8] = ht
np.save("/work/target_start.npy", target_start)

record = dict(periods=periods, source_phases=source_phases,
              target_phases=phases, amplitudes=list(map(float, amplitudes)))
with open("/work/design.json", "w") as f:
    json.dump(record, f, indent=2)
print(record)
print("Target h0:", ht)
print("Target W:\n", Wt)
print("Target b:", bt)
print("Target V:\n", Vt)
