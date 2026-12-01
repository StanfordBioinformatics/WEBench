# WHY: Construct the six-unit network from symbolic clock/counter algebra and CRT,
# without evaluating either network or fitting to behavioral observations.
import numpy as np
from math import gcd
from sympy.ntheory.modular import solve_congruence

A, bias, readout, initial = W["W"], W["b"], W["V"], W["h0"]

def clock_parameters(counter, pulse):
    step = bias[counter]
    pulse_scale = A[pulse, counter] * step
    period = int(-A[counter, pulse] * pulse_scale / step)
    initial_phase = int(initial[counter] / step)
    residue = (period - 1 - initial_phase) % period
    return period, residue, pulse_scale

PA, a, ampA = clock_parameters(8, 0)
PC, cc, ampC = clock_parameters(11, 15)
PD, d, ampD = clock_parameters(3, 12)

def crt_pair(r1, p1, r2, p2):
    residue, period = solve_congruence((int(r1), int(p1)), (int(r2), int(p2)))
    return int(residue), int(period)

# Unit 4 delays the period-10 pulse; unit 6 adds another delay.
e, PE = crt_pair(cc + 2, PC, d + 1, PD)

# First event counter: one input event adds one normalized count.
event_amplitude = -bias[6]
increment_B = A[10, 6] * event_amplitude
modulus_B = int(-bias[5] / increment_B) + 1
initial_count_B = int(initial[10] / increment_B)
PB = modulus_B * PE
b_phase = (e + (modulus_B - initial_count_B - 1) * PE + 1) % PB

# Unit 7 delays the first counter's firing.
delayed_B_phase = (b_phase + 1) % PB
delayed_B_amplitude = A[7, 5] * increment_B

# Second event counter.
increment_Q = A[1, 7] * delayed_B_amplitude
threshold_Q = -bias[9] / A[9, 1]
modulus_Q = int(threshold_Q / increment_Q) + 1
initial_count_Q = int(initial[1] / increment_Q)
PQ = modulus_Q * PB
q_phase = (delayed_B_phase
           + (modulus_Q - initial_count_Q - 1) * PB + 1) % PQ

# Output-event congruences, including the readout-gate delays.
y0_phase, y0_period = crt_pair(a + 1, PA, q_phase + 1, PQ)
y2_phase, y2_period = crt_pair(a + 2, PA, b_phase + 1, PB)
source_events = [
    (y0_phase, y0_period),
    (delayed_B_phase, PB),
    (y2_phase, y2_period),
    (q_phase, PQ),
]

rate = int(W["rate"][0])
def reclock(residue, period):
    g = gcd(rate, period)
    if residue % g:
        return None
    new_period = period // g
    new_residue = ((residue // g)
                   * pow(rate // g, -1, new_period)) % new_period
    return new_residue, new_period

sampled_events = [reclock(*event) for event in source_events]
amplitudes = [
    readout[0, 13] * (-bias[13]),
    readout[1, 7] * delayed_B_amplitude,
    readout[2, 16] * (-bias[16]),
]

target_W = np.zeros((6, 6), dtype=np.float64)
target_b = np.zeros(6, dtype=np.float64)
target_V = np.zeros((4, 6), dtype=np.float64)
target_h0 = np.zeros(6, dtype=np.float64)

for output in range(3):
    residue, period = sampled_events[output]
    x, pulse = 2 * output, 2 * output + 1
    target_W[x, x] = target_W[pulse, x] = 1
    target_W[x, pulse] = target_W[pulse, pulse] = -period
    target_b[x] = 1
    target_b[pulse] = 3 - period
    target_h0[x] = (period - 1 - residue) % period
    target_h0[pulse] = float(residue == 0)
    target_V[output, pulse] = amplitudes[output]

assert sampled_events[3] is None
np.savez("/work/answer.npz",
         W=target_W, b=target_b, V=target_V,
         c=np.array(W["c"], dtype=np.float64, copy=True), h0=target_h0)

# Starting states for permitted EXECUTE validation.
np.save("/work/source_start.npy", np.asarray(initial)[None, :])
padded_target_start = np.zeros((1, 17), dtype=np.float64)
padded_target_start[0, :6] = target_h0
np.save("/work/target_start.npy", padded_target_start)

print("Base clock periods:", PA, PC, PD)
print("Source event (residue, period):", source_events)
print("Sampled event (residue, period):", sampled_events)
print("Target W:\n", target_W)
print("Target b:", target_b)
print("Target V:\n", target_V)
print("Target h0:", target_h0)
