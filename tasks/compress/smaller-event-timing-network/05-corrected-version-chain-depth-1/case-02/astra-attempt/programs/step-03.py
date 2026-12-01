# WHY: Construct the compressed network by an analytic modular-clock
# transformation of the source parameters. No network is executed here.
import json
import numpy as np
from sympy.ntheory.modular import solve_congruence

N = np.load("/work/normalized_parameters.npz")
A, b, z0 = N["W"], N["b"], N["h0"]

def integer(x):
    assert float(x).is_integer()
    return int(x)

def counter_parameters(r, p):
    period = integer(-A[r, p])
    assert A[r, r] == A[p, r] == 1
    assert A[p, p] == -period
    assert b[r] == 1 and b[p] == 3-period
    phase = integer(z0[r])
    assert 0 <= phase < period-1 and z0[p] == 0
    return period, phase

PA, rA = counter_parameters(0, 1)
PB, rB = counter_parameters(3, 4)
PC, rC = counter_parameters(6, 7)

# The reset sensors sb and sc have phases -rB and -rC.
reset_phase, reset_period = map(int, solve_congruence(
    ((-rB) % PB, PB), ((-rC) % PC, PC)))
assert reset_phase > 0

# sb/sc -> g -> e contributes two delays.
# e counts input events, pe fires on count K, then resets one step later.
K = integer(-A[12, 13])
initial_count = integer(z0[12])
assert A[12, 12] == A[13, 12] == 1
assert A[13, 13] == -K
assert A[12, 14] == A[13, 14] == 1
assert b[12] == 0 and b[13] == 1-K
assert z0[13] == 0 and 0 <= initial_count < K
assert reset_period > 2
event_period = K * reset_period
event_phase = reset_phase + 2 + (K-1-initial_count)*reset_period
assert 0 < event_phase < event_period

# u detects the coincidence of pa and pe; v delays u.
a_pulse_phase = PA-1-rA
coincidence_phase, coincidence_period = map(int, solve_congruence(
    (a_pulse_phase, PA), (event_phase, event_period)))

periods = [coincidence_period, event_period,
           event_period, coincidence_period]
phases = [coincidence_phase+2, event_phase,
          event_phase+1, coincidence_phase+1]
amplitudes = [3, 5, 2, 4]

A8 = np.zeros((8, 8), dtype=np.float64)
b8 = np.zeros(8, dtype=np.float64)
C8 = np.zeros((4, 8), dtype=np.float64)
h8 = np.zeros(8, dtype=np.float64)

# Generic pulse clock:
# r' = relu(r - P*p + 1)
# p' = relu(r - P*p + 3-P).
# Its invariant cycle has p=1 exactly at r=P-1.
for j, (period, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    assert 0 < phase < period
    r, p = 2*j, 2*j+1
    A8[r, r] = A8[p, r] = 1
    A8[r, p] = A8[p, p] = -period
    b8[r], b8[p] = 1, 3-period
    h8[r] = period-1-phase
    C8[j, p] = amplitude

np.savez("/work/answer.npz", W=A8, b=b8, V=C8,
         c=N["c"].copy(), h0=h8)
target_start = np.zeros((1, 18), dtype=np.float64)
target_start[0, :8] = h8
np.save("/work/target_start.npy", target_start)

metadata = {
    "construction": "symbolic modular-clock replacement; no behavior fitting",
    "periods": periods, "pulse_phases": phases,
    "amplitudes": amplitudes,
    "reset_period": reset_period, "reset_phase": reset_phase,
    "event_divisor": K
}
with open("/work/design.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))
print("Target initial-state tensor:", h8)
print("Largest parameter magnitude:",
      max(np.max(np.abs(x)) for x in [A8, b8, C8, N["c"], h8]))
