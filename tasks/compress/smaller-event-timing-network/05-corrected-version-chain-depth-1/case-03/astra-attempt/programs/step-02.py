# WHY: Synthesize pulse-clock weights by an analytic phase transformation
# of the source counters. No network trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, s = [np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0")]
p = int(-A[3, 3])
q = int(-A[7, 7])
scale_x = b[13]
scale_u = b[10]
x0 = int(s[13] / scale_x)
u0 = int(s[10] / scale_u)

period = p * q
joint0 = int(crt([p, q], [x0, u0])[0])
coincidence_phase = int(crt([p, q], [p - 1, 0])[0])
firing_phase = (coincidence_phase + 1) % period
f_phase0 = (joint0 - firing_phase + period - 1) % period

f_amplitude = -b[4]
accumulator_step = A[1, 4] * f_amplitude
d_amplitude = A[11, 1] * accumulator_step
event_modulus = int(-b[11] / d_amplitude + 1)
long_period = period * event_modulus
accumulator0 = int(s[1] / accumulator_step)
d_phase0 = (period * accumulator0 + f_phase0 - 1) % long_period

periods = np.array([period, long_period, period, long_period], dtype=np.int64)
phases = np.array([
    f_phase0,
    d_phase0,
    (f_phase0 - 1) % period,
    (d_phase0 - 1) % long_period
], dtype=np.float64)

# For each pair (z,e):
# z' = relu(z - P*e + 1), e' = relu(z - P*e + 3-P).
# On z in {0,...,P-1}, e=max(z-(P-2),0), this is a modular clock.
Tw = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
Tv = np.zeros((4, 8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)
for j, P in enumerate(periods):
    i = 2*j
    Tw[i:i+2, i:i+2] = [[1, -int(P)], [1, -int(P)]]
    Tb[i:i+2] = [1, 3-int(P)]
    Th[i] = phases[j]

Th[1] = s[4] / f_amplitude
Th[3] = s[11] / d_amplitude
Th[5] = s[12] / (A[12, 4] * f_amplitude)
Th[7] = s[2] / (A[2, 11] * d_amplitude)

Tv[0, 1] = V[0, 4] * f_amplitude
Tv[1, 3] = V[1, 11] * d_amplitude
Tv[2, 5] = V[2, 12] * A[12, 4] * f_amplitude
Tv[3, 7] = V[3, 2] * A[2, 11] * d_amplitude
np.savez("/work/answer.npz", W=Tw, b=Tb, V=Tv, c=c.copy(), h0=Th)

# Prepare verification inputs covering all seven event-counter residues.
# These are independently specified starting states, not computed trajectories.
source_inputs = np.repeat(s[None, :], event_modulus, axis=0)
target_inputs = np.zeros((event_modulus, 14), dtype=np.float64)
target_inputs[:, :8] = Th
for a in range(event_modulus):
    source_inputs[a, 1] = accumulator_step * a
    target_inputs[a, 2] = (period*a + f_phase0 - 1) % long_period
    target_inputs[a, 6] = (period*a + f_phase0 - 2) % long_period
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

print("Clock periods:", periods.tolist())
print("Initial target state:", Th.tolist())
print("Output weights:\n", Tv)
print("Wrote /work/answer.npz and seven paired verification inputs.")
