# WHY: Construct the target analytically from counter periods, initial phases,
# coincidence congruences, and delays. No trajectories are generated or fitted.
import numpy as np
from sympy.ntheory.modular import crt

Z = np.load("/work/canonical_weights.npz")
M, initial = Z["W"], Z["h0"]
Nc, Ni, Ng = int(-M[0,1]), int(-M[3,4]), int(-M[5,6])
Nk, Na = int(-M[9,10]), int(-M[12,13])

# Coincidence gate: Czero and Itop, followed by one synchronous update.
gate_phase, p_period = map(int, crt(
    [Nc, Ni], [(-int(initial[0])) % Nc,
               (Ni - 1 - int(initial[3])) % Ni]))
p_phase = (gate_phase + 1) % p_period

# Event-counting counters, followed by the explicit delay D.
k_period = Nk * p_period
k_phase = (p_phase + (Nk - int(initial[9]) - 1)*p_period + 1) % k_period
d_phase = (k_phase + 1) % k_period
a_period = Na * k_period
a_phase = (d_phase + (Na - int(initial[12]) - 1)*k_period + 1) % a_period

# Coincidence of Gzero with Ktop, followed by one synchronous update.
q_gate, q_period = map(int, crt(
    [Ng, k_period], [(-int(initial[5])) % Ng, k_phase]))
q_phase = (q_gate + 1) % q_period

periods = [a_period, k_period, p_period, q_period]
source_phases = [a_phase, d_phase, p_phase, q_phase]
rate = int(W["rate"][0])
target_phases = [(a * pow(rate, -1, n)) % n
                 for a, n in zip(source_phases, periods)]

# A pair represents x in {0,...,N-1} and p = relu(x-(N-2)).
# x' = relu(x-N*p+1), p' = relu(x-N*p+3-N).
# Its pulse phase is set entirely by its initial counter coordinate.
A = np.zeros((8,8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4,8), dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)
for j, (n, phase, gain) in enumerate(zip(periods, target_phases, [1,5,2,4])):
    k = 2*j
    A[k:k+2, k] = 1
    A[k:k+2, k+1] = -n
    b[k:k+2] = [1, 3-n]
    h0[k:k+2] = [n-1-phase, int(phase == 0)]
    V[j,k+1] = gain

np.savez("/work/answer.npz", W=A, b=b, V=V,
         c=np.array(W["c"], dtype=np.float64), h0=h0)
np.save("/work/source_initial.npy", W["h0"][None,:])
np.save("/work/target_initial.npy", np.pad(h0, (0,13))[None,:])
print("Periods:", periods)
print("Source phases:", source_phases)
print("Reclocked phases:", target_phases)
print("Target initial state:", h0)
print("Saved /work/answer.npz")
