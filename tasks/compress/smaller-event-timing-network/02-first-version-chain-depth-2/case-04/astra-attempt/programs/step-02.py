# WHY: Verify an exact weight-based normalization, then synthesize periodic-event
# clocks by modular arithmetic. No network trajectory or activation is evaluated.
import numpy as np
import json
from sympy.ntheory.modular import crt

src = {k: np.array(v, copy=True) for k, v in W.items()}
names = ["A", "Ap", "B", "Bp", "Bz", "C", "Cp",
         "F", "D", "Dp", "G", "E", "Ep", "L"]
idx = np.array([6, 8, 15, 17, 10, 16, 5, 9, 14, 19, 7, 3, 12, 4])
scale = np.array([32, 1/8, 1/2, 32, 32, 8, 16,
                  1/2, 8, 1/2, 1/16, 2, 8, 1/32], dtype=np.float64)
pos = {n: i for i, n in enumerate(names)}
omitted = np.array(sorted(set(range(20)) - set(idx)))
assert np.all(src["W"][np.ix_(idx, omitted)] == 0)
assert np.all(src["V"][:, omitted] == 0)

M = scale[:, None] * src["W"][np.ix_(idx, idx)] / scale[None, :]
bias = scale * src["b"][idx]
head = src["V"][:, idx] / scale[None, :]

expected = np.zeros_like(M)
expected_b = np.zeros(14)
def equation(name, terms, constant):
    i = pos[name]
    for n, coefficient in terms.items():
        expected[i, pos[n]] = coefficient
    expected_b[i] = constant

equation("A",  {"A": 1, "Ap": -6}, 1)
equation("Ap", {"A": 1, "Ap": -6}, -3)
equation("B",  {"B": 1, "Bp": -13}, 1)
equation("Bp", {"B": 1, "Bp": -13}, -10)
equation("Bz", {"B": -1, "Bp": 13}, 0)
equation("C",  {"C": 1, "Cp": -7}, 1)
equation("Cp", {"C": 1, "Cp": -7}, -4)
equation("F",  {"Ap": 1, "Bz": 1}, -1)
equation("D",  {"D": 1, "F": 1, "Dp": -8}, 0)
equation("Dp", {"D": 1, "F": 1, "Dp": -8}, -7)
equation("G",  {"Cp": 1, "Dp": 1}, -1)
equation("E",  {"E": 1, "G": 1, "Ep": -6}, 0)
equation("Ep", {"E": 1, "G": 1, "Ep": -6}, -5)
equation("L",  {"Ep": 1}, 0)
expected_head = np.zeros((4, 14))
expected_head[0, pos["Ep"]] = 1
expected_head[1, pos["F"]] = 2
expected_head[2, pos["G"]] = 4
expected_head[3, pos["L"]] = 1
assert np.array_equal(M, expected)
assert np.array_equal(bias, expected_b)
assert np.array_equal(head, expected_head)
assert np.array_equal(src["c"], [2, -1, -2, -2])

# Symbolic mechanism:
# A clock pair has q'=[q+1-Pp]+, p'=[q+1-Pp-(P-2)]+.
# On q in {0,...,P-1}, p=1{q=P-1}, it advances modulo P.
# ReLU(a+b-1) is conjunction on binary events.
# A divider q'=[q+f-mp]+, p'=[q+f-mp-(m-1)]+
# emits on every m-th incoming event, with initial count q.
def compressed_initial(source_initial):
    z = scale * source_initial[idx]  # Coordinate transform of supplied h0.
    a0, b0, c0, d0, e0 = (
        int(z[pos[n]]) for n in ["A", "B", "C", "D", "E"]
    )
    assert all(z[pos[n]] == 0 for n in
               ["Ap", "Bp", "Bz", "Cp", "F", "Dp", "G", "Ep", "L"])
    assert 0 <= a0 <= 4 and 1 <= b0 <= 11 and 0 <= c0 <= 5
    assert 0 <= d0 < 8 and 0 <= e0 < 6

    period_f = 6 * 13
    phase_f = (int(crt([6, 13], [(5-a0) % 6, (-b0) % 13])[0]) + 1) % period_f

    period_dp = 8 * period_f
    phase_dp = phase_f + (8-d0-1)*period_f + 1
    assert 0 < phase_dp < period_dp

    period_g = 7 * period_dp
    phase_g = (int(crt([7, period_dp],
                      [(6-c0) % 7, phase_dp])[0]) + 1) % period_g

    period_ep = 6 * period_g
    phase_ep = phase_g + (6-e0-1)*period_g + 1
    periods = [period_f, period_g, period_ep]
    phases = [phase_f, phase_g, phase_ep]
    assert all(0 < p < P for p, P in zip(phases, periods))

    initial = np.zeros(8, dtype=np.float64)
    for k, (P, p) in enumerate(zip(periods, phases)):
        initial[2*k] = P - 1 - p
    return initial, periods, phases

initial, periods, phases = compressed_initial(src["h0"])
tw = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4, 8), dtype=np.float64)
for k, P in enumerate(periods):
    q, pulse = 2*k, 2*k+1
    tw[q, q] = tw[pulse, q] = 1
    tw[q, pulse] = tw[pulse, pulse] = -P
    tb[q] = 1
    tb[pulse] = 3-P
tw[6, 5] = 1
tv[0, 5] = 1
tv[1, 1] = 2
tv[2, 3] = 4
tv[3, 6] = 1
np.savez("/work/answer.npz", W=tw, b=tb, V=tv,
         c=src["c"].astype(np.float64), h0=initial)

# Independently chosen alternate starting counts exercise downstream events.
# These are test inputs, not a computed continuation of the source trajectory.
alternate_source = src["h0"].copy()
alternate_source[16] = 4/8
alternate_source[14] = 7/8
alternate_source[3] = 5/2
alternate_target, alternate_periods, alternate_phases = compressed_initial(alternate_source)
assert alternate_periods == periods

inputs = np.zeros((4, 20), dtype=np.float64)
inputs[0] = src["h0"]
inputs[1, :8] = initial
inputs[2] = alternate_source
inputs[3, :8] = alternate_target
np.save("/work/execute_inputs.npy", inputs)
with open("/work/design.json", "w") as f:
    json.dump({"periods": periods, "phases": phases,
               "alternate_phases": alternate_phases,
               "input_rows": ["source_original", "target_original",
                              "source_alternate", "target_alternate"]}, f)
print("Exact normalized weight equations verified.")
print("Clock periods:", periods)
print("Clock phase parameters:", phases)
print("Alternate phase parameters:", alternate_phases)
print("Target h0:", initial)
print("Saved /work/answer.npz and /work/execute_inputs.npy")
