# WHY: Construct the target by algebraic event-timing transformations.
# This computes clock parameters only; it does not execute either network.
import numpy as np
import math
import json
from sympy.ntheory.modular import solve_congruence

S = W
N = np.load("/work/normalized_source.npz")
A, b, initial = N["W"], N["b"], N["h0"]

def base_clock(counter, pulse):
    period = int(-A[counter, pulse])
    assert A[counter, counter] == 1
    assert b[counter] == 1
    assert A[pulse, counter] == 1
    assert A[pulse, pulse] == -period
    assert b[pulse] == 3 - period
    assert initial[pulse] == 0
    phase = int(initial[counter])
    assert 0 <= phase < period - 1
    # A progression is represented by (first-event parameter, period).
    return (period - 1 - phase, period)

def delay(progression, amount=1):
    first, period = progression
    return first + amount, period

def coincidence(left, right):
    a, P = left
    b, Q = right
    solution = solve_congruence((a % P, P), (b % Q, Q))
    assert solution is not None
    first, period = map(int, solution)
    lower = max(a, b)
    if first < lower:
        first += ((lower - first + period - 1) // period) * period
    return first, period

def count_events(progression, counter, pulse, driving_unit):
    first, period = progression
    modulus = int(-A[counter, pulse])
    assert A[counter, counter] == 1
    assert A[counter, driving_unit] == 1
    assert b[counter] == 0
    assert A[pulse, counter] == 1
    assert A[pulse, pulse] == -modulus
    assert A[pulse, driving_unit] == 1
    assert b[pulse] == 1 - modulus
    count = int(initial[counter])
    assert 0 <= count < modulus and initial[pulse] == 0
    return first + (modulus - count - 1) * period + 1, modulus * period

p11 = base_clock(6, 0)
p10 = base_clock(15, 9)
p8 = base_clock(19, 3)
z = delay(coincidence(p11, delay(p10)))
pA = count_events(z, 8, 2, 16)
u = delay(coincidence(pA, p8))
pB = count_events(u, 7, 18, 17)
dB = delay(pB)

rate = int(S["rate"][0])
def reclock(progression):
    first, period = progression
    g = math.gcd(rate, period)
    if first % g:
        return None
    P = period // g
    phase = ((first // g) * pow(rate // g, -1, P)) % P
    if rate * phase < first:
        phase += ((first - rate * phase + rate * P - 1)
                  // (rate * P)) * P
    # This instance requires no delayed-onset correction.
    assert 0 < phase < P
    return phase, P

source_parameters = [u, pB, z, dB]
target_parameters = [reclock(p) for p in source_parameters]
assert target_parameters[1] is None
print("Source event parameters:", source_parameters)
print("Re-clocked event parameters:", target_parameters)

T_W = np.zeros((6, 6), dtype=np.float64)
T_b = np.zeros(6, dtype=np.float64)
T_V = np.zeros((4, 6), dtype=np.float64)
T_h0 = np.zeros(6, dtype=np.float64)
T_c = np.array(S["c"], dtype=np.float64, copy=True)
amplitudes = [N["V"][0, 17], N["V"][1, 18],
              N["V"][2, 16], N["V"][3, 13]]

pair = 0
for output, parameters in enumerate(target_parameters):
    if parameters is None:
        continue
    phase, period = parameters
    x, p = 2 * pair, 2 * pair + 1
    T_W[x, x], T_W[x, p] = 1, -period
    T_W[p, x], T_W[p, p] = 1, -period
    T_b[x], T_b[p] = 1, 3 - period
    T_h0[x] = period - 1 - phase
    T_V[output, p] = amplitudes[output]
    pair += 1
assert pair == 3

np.savez("/work/answer.npz",
         W=T_W, b=T_b, V=T_V, c=T_c, h0=T_h0)
np.save("/work/source_start.npy", np.asarray(S["h0"])[None, :])
np.save("/work/target_start.npy", np.pad(T_h0, (0, 14))[None, :])
with open("/work/design.json", "w") as f:
    json.dump({"source_event_parameters": source_parameters,
               "target_event_parameters": target_parameters,
               "rate": rate}, f)

for name, value in dict(W=T_W, b=T_b, V=T_V, c=T_c, h0=T_h0).items():
    print(name, value)
