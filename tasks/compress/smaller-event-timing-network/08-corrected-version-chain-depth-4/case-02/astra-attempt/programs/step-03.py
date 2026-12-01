# WHY: Compile the symbolic counter/delay/gate mechanism into four independent
# two-unit clocks. This uses weight-derived parameters, not network rollouts.
import numpy as np
import json
from sympy.ntheory.modular import crt

z = np.load("/work/normalized_source.npz")
names = list(z["names"])
initial = dict(zip(names, z["h0"]))

# A schedule is (period, phase). These operators transform symbolic schedules;
# they never evaluate outputs or hidden states at any selected time.
def oscillator(period, initial_clock):
    return (int(period), int(period - 1 - initial_clock))

def delay(schedule):
    period, phase = schedule
    result = (period, (phase + 1) % period)
    assert result[1] != 0  # zero initial delay is compatible with the schedule
    return result

def divider(schedule, modulus, initial_count):
    period, phase = schedule
    residue = phase + 1 + (modulus - int(initial_count) - 1) * period
    assert 0 < residue < modulus * period
    return (modulus * period, residue)

def delayed_coincidence(left, right):
    solution, period = crt([left[0], right[0]], [left[1], right[1]])
    return delay((int(period), int(solution)))

s = {}
s["pulse7"] = oscillator(7, initial["clock7a"])
assert initial["clock7a"] == initial["clock7b"]
assert initial["pulse7a"] == initial["pulse7b"] == 0
s["pulse9"] = oscillator(9, initial["clock9"])
s["delay9"] = delay(s["pulse9"])
s["delay7a"] = delay(s["pulse7"])
s["delay7twice"] = delay(s["delay7a"])
s["pulse5a"] = divider(s["delay7a"], 5, initial["count5a"])
s["gate"] = delayed_coincidence(s["delay9"], s["pulse5a"])
s["pulse5b"] = divider(s["gate"], 5, initial["count5b"])
s["delay5b"] = delay(s["pulse5b"])
s["pulse6a"] = divider(s["delay5b"], 6, initial["count6a"])
s["pulse6b"] = divider(s["pulse6a"], 6, initial["count6b"])
s["out_and"] = delayed_coincidence(s["delay9"], s["delay7twice"])

output_names = ["pulse6b", "delay7twice", "out_and", "delay5b"]
amplitudes = [1, 2, 1, 3]
A = np.zeros((8,8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4,8), dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)
for j, name in enumerate(output_names):
    period, phase = s[name]
    k = 2*j
    # x' = relu(x - period*p + 1)
    # p' = relu(x - period*p + 3 - period)
    A[k:k+2, k:k+2] = [[1, -period], [1, -period]]
    b[k:k+2] = [1, 3-period]
    h0[k] = period - 1 - phase
    assert 0 <= h0[k] <= period - 2
    V[j, k+1] = amplitudes[j]

np.savez("/work/answer.npz", W=A, b=b, V=V, c=z["c"], h0=h0)
np.save("/work/target_initial.npy", np.pad(h0, (0,15))[None,:])
with open("/work/symbolic_schedules.json", "w") as f:
    json.dump(s, f, indent=2)
print("Symbolic schedules (period, phase):", s)
print("Target initial state:", h0)
print("Target biases:", b)
print("All target entries are integers:",
      all(np.all(a == np.rint(a)) for a in [A,b,V,z["c"],h0]))
