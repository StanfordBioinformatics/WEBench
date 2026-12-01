# WHY: Normalize the weight equations, derive event phases algebraically,
# and write four independent two-unit clocks without executing a network.
import numpy as np
from sympy.ntheory.modular import crt

names = ["rC", "rB", "rA", "F", "xA", "xC", "a",
         "qB", "E", "qC", "xB", "qA", "p", "D"]
scale = np.array([1, 16, 1/16, 16, 1/32, 16, 16,
                  16, 32, 1/32, 1/32, 1/4, 8, 1/8], dtype=np.float64)
A = scale[:, None] * W["W"] / scale[None, :]
bb = scale * W["b"]
VV = W["V"] / scale[None, :]
z0 = scale * W["h0"]  # coordinate transformation of the supplied initial tensor
for i, name in enumerate(names):
    terms = [(names[j], float(A[i, j])) for j in np.flatnonzero(A[i])]
    print(name, "incoming:", terms, "bias:", bb[i], "initial:", z0[i])
print("Normalized output matrix:\n", VV)

# Invariant for a period-P clock:
# (x,p)=(k,0), 0<=k<=P-2, or (P-1,1).
# The recurrence advances cyclically through these P states.
PA, PB, PC = int(-A[4, 11]), int(-A[10, 7]), int(-A[5, 9])
phase_qA = PA - 1 - int(z0[4])
phase_qB = PB - 1 - int(z0[10])
phase_qC = PC - 1 - int(z0[5])

bc, period_E = map(int, crt([PB, PC], [phase_qB, phase_qC]))
phase_E = (bc + 1) % period_E
phase_rA = (phase_qA + 1) % PA
af, period_F = map(int, crt([PA, period_E], [phase_rA, phase_E]))
phase_F = (af + 1) % period_F

divisor = int(-A[6, 12])
phase_p = phase_E + (divisor - int(z0[6]) - 1) * period_E + 1
period_p = divisor * period_E

periods = [period_F, period_F, period_p, period_E]
phases = [(phase_F + 1) % period_F, phase_F, phase_p, phase_E]
amplitudes = [1, 1, 2, 4]
print("Output (period, phase, amplitude):",
      list(zip(periods, phases, amplitudes)))

Wt = np.zeros((8, 8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4, 8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)
for j, (period, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    i = 2*j
    Wt[i:i+2, i:i+2] = [[1, -period], [1, -period]]
    bt[i:i+2] = [1, 2-period]
    ht[i] = (period - 1 - phase) % period
    ht[i+1] = float(ht[i] == period-1)
    Vt[j, i+1] = amplitude

np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt,
         c=np.array(W["c"], dtype=np.float64, copy=True), h0=ht)
np.save("/work/source_start.npy", np.asarray(W["h0"])[None, :])
target_start = np.zeros((1, 14), dtype=np.float64)
target_start[0, :8] = ht
np.save("/work/target_start.npy", target_start)
print("Target h0:", ht)
