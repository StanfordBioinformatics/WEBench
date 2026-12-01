# WHY: Construct the target analytically from modular-clock equations; no trajectories or fitting.
import numpy as np
from sympy.ntheory.modular import crt

N = np.load("/work/normalized.npz")
A, C, z = N["W"], N["V"], N["h0"]

P10, P11, P7 = (int(-A[i,i]) for i in [18,16,11])
wrap_phases = [-int(z[i]) % p for i,p in zip([1,6,14], [P10,P11,P7])]
joint, period1 = map(int, crt([P10,P11], wrap_phases[:2]))
phase1 = joint + 1

counter5 = int(-A[8,8])
carry5_phase = phase1 + (counter5-int(z[9])-1)*period1 + 1
carry5_period = counter5*period1
joint2, period2 = map(int, crt([carry5_period,P7], [carry5_phase,wrap_phases[2]]))
phase2 = joint2 + 1

counter7 = int(-A[0,0])
period3 = counter7*period2
phase3 = phase2 + (counter7-int(z[12])-1)*period2 + 1
periods = [period1, period2, period3, period3]
source_phases = [phase1, phase2, phase3, phase3+1]
rate = int(W["rate"][0])
phases = [(a*pow(rate,-1,p)) % p for a,p in zip(source_phases,periods)]
amplitudes = [C[j,i] for j,i in enumerate([5,3,0,15])]

# Invariant clock states: (x,pulse)=(k,0) for 0<=k<=P-2,
# or (P-1,1). The recurrence advances this cycle by one position.
T = np.zeros((8,8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4,8), dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)
for j,(p,f,a) in enumerate(zip(periods,phases,amplitudes)):
    i = 2*j
    T[i:i+2,i:i+2] = [[1,-p],[1,-p]]
    b[i:i+2] = [1,3-p]
    h0[i] = (p-1-f) % p
    h0[i+1] = float(f == 0)
    V[j,i+1] = a
np.savez("/work/answer.npz", W=T, b=b, V=V,
         c=np.array(N["c"], dtype=np.float64), h0=h0)
start = np.zeros((1,19), dtype=np.float64)
start[0,:8] = h0
np.save("/work/target_start.npy", start)

print("periods:", periods)
print("source phases (from congruences):", source_phases)
print("target phases:", phases)
print("amplitudes:", amplitudes)
print("target h0:", h0)
print("target W:\n", T)
print("target b:", b)
