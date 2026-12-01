# WHY: Write an analytic modular-clock replacement from the source weights.
# No source or candidate trajectory is evaluated here.
import numpy as np
import json

S = W["W"]
sv = W["V"]
sh = W["h0"]
rate = int(W["rate"][0])

A = int(-S[8, 9] / 8)
B = int(-4 * S[10, 7])
M1 = int(-S[15, 15])
M2 = int(-S[13, 13])
P = A * B
Q = P * M1 * M2
periods = [P, Q, P, Q]

gains = [
    sv[0, 14] * S[14, 0],
    sv[1, 5] * S[5, 13] / 2,
    sv[2, 0],
    sv[3, 13] / 2,
]

# Symbolic phase transformation for the inspected invariant family:
# a=h8/2, b=h10 are ordinary modular clock coordinates.
# q=32*h4 and s=h3/4 are event-counter coordinates, with zero carries.
# CRT supplies the coincidence phase; each event-counter layer adds
# its counter offset and one synchronous update delay.
def transformed_initial(h):
    a = int(h[8] / 2)
    bb = int(h[10])
    q = int(32 * h[4])
    s = int(h[3] / 4)
    assert h[15] == 0 and h[13] == 0
    assert 0 <= q < M1 and 0 <= s < M2

    ar = (-a) % A
    br = (-bb) % B
    coincidence = (ar + A * (((br - ar) * pow(A, -1, B)) % B)) % P
    event_phase = coincidence + 1
    divided_phase = (
        event_phase
        + P * ((M1 - 1 - q) + M1 * (M2 - 1 - s))
        + 2
    )
    phases = [event_phase + 1, divided_phase + 1,
              event_phase, divided_phase]
    result = np.zeros(8, dtype=np.float64)
    for j, (period, phase) in enumerate(zip(periods, phases)):
        accelerated_phase = (pow(rate, -1, period) * phase) % period
        coordinate = (period - 1 - accelerated_phase) % period
        result[2*j] = coordinate
        result[2*j+1] = float(coordinate == period - 1)
    return result

tw = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4, 8), dtype=np.float64)
for j, period in enumerate(periods):
    x, p = 2*j, 2*j+1
    # Invariant: x in {0,...,period-1}, p=1 iff x=period-1.
    # x'=relu(x-period*p+1), p'=relu(x-period*p+3-period).
    tw[x, x] = tw[p, x] = 1
    tw[x, p] = tw[p, p] = -period
    tb[x] = 1
    tb[p] = 3 - period
    tv[j, p] = gains[j]

target = dict(W=tw, b=tb, V=tv,
              c=np.array(W["c"], dtype=np.float64, copy=True),
              h0=transformed_initial(sh))
np.savez("/work/answer.npz", **target)

# Predeclare tests before seeing behavior: the supplied initial state
# and two independently chosen event-counter states in the same family.
source_inputs = np.repeat(sh[None, :], 3, axis=0).copy()
source_inputs[1, 3] = 4 * (M2 - 1)
source_inputs[2, 3] = 4 * (M2 - 1)
source_inputs[2, 4] = 0
target_inputs = np.zeros((3, 16), dtype=np.float64)
for i in range(3):
    target_inputs[i, :8] = transformed_initial(source_inputs[i])
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

with open("/work/design.json", "w") as f:
    json.dump({"periods": periods, "gains": [float(g) for g in gains],
               "rate": rate}, f)
for name, value in target.items():
    print(name, value)
