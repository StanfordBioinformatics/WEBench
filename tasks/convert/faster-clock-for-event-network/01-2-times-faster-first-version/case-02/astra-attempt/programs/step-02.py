# WHY: Analytically collapse the source's modular clocks and event counters
# into three two-unit pulse clocks. No network is evaluated here.
import numpy as np
from sympy.ntheory.modular import solve_congruence

src0 = np.array(W["h0"], dtype=np.float64, copy=True)
rate = int(W["rate"][0])

# Normalized source clocks:
# A: modulus 14, initial coordinate h[8]/2
# B: modulus 11, initial coordinate 8*h[2]
# D: modulus 12, initial coordinate 8*h[12]
# E: divide coincidence events by 8, coordinate h[1]/16
# F: divide E events by 5, coordinate 2*h[7]
def analytic_clock_parameters(s):
    a, bb, d = int(s[8]/2), int(8*s[2]), int(8*s[12])
    e, f = int(s[1]/16), int(2*s[7])
    assert a % 2 == 0 and d % 2 == 0
    assert 0 <= a <= 12 and 0 <= bb <= 9 and 0 <= d <= 10
    assert 0 <= e <= 7 and 0 <= f <= 4

    ab = solve_congruence((13-a, 14), (10-bb, 11))
    ab_phase, ab_period = map(int, ab)
    z_phase = ab_phase + 1

    e_period = 8 * ab_period
    e_phase = z_phase + (7-e)*ab_period + 1

    coincidence = solve_congruence((e_phase, e_period), (11-d, 12))
    assert coincidence is not None
    cd_phase, cd_period = map(int, coincidence)
    cd_phase += 1

    f_period = 5 * e_period
    f_phase = e_phase + (4-f)*e_period + 1

    periods = np.array([ab_period, cd_period, f_period], dtype=np.int64)
    phases = np.array([z_phase, cd_phase, f_phase], dtype=np.int64)
    assert np.all(periods % rate == 0)
    assert np.all(phases % rate == 0)
    return periods // rate, phases // rate

periods, phases = analytic_clock_parameters(src0)

# For period P:
# x' = relu(x - P*p + 1)
# p' = relu(x - P*p + 3-P)
# On its invariant integer cycle, p is a unit pulse once every P steps.
Tw = np.zeros((6, 6), dtype=np.float64)
Tb = np.zeros(6, dtype=np.float64)
Tv = np.zeros((4, 6), dtype=np.float64)
Tc = np.array([-1, 2, 2, 2], dtype=np.float64)

for k, P in enumerate(periods):
    j = 2*k
    Tw[j:j+2, j:j+2] = [[1, -int(P)], [1, -int(P)]]
    Tb[j:j+2] = [1, 3-int(P)]

Tv[1, 1] = 2
Tv[0, 3] = 3
Tv[2, 5] = 3

def target_start(s):
    pp, ph = analytic_clock_parameters(s)
    assert np.array_equal(pp, periods)
    h = np.zeros(6, dtype=np.float64)
    h[::2] = (pp - 1 - ph) % pp
    return h

Th0 = target_start(src0)
np.savez("/work/answer.npz", W=Tw, b=Tb, V=Tv, c=Tc, h0=Th0)

# Predetermined invariant-domain test starts, including starts that
# exercise the coincidence and divided-event gates early.
starts = [src0]
s = src0.copy()
s[1], s[7], s[12] = 112, 2, 0.25
starts.append(s)
s = src0.copy()
s[8], s[2], s[1], s[7], s[12] = 24, 1.125, 112, 2, 1
starts.append(s)

source_inputs = np.stack(starts)
candidate_inputs = np.zeros((len(starts), 18), dtype=np.float64)
for i, s in enumerate(starts):
    candidate_inputs[i, :6] = target_start(s)

np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/candidate_inputs.npy", candidate_inputs)
np.savez("/work/clock_design.npz", periods=periods, phases=phases)

print("Target clock periods:", periods)
print("Target clock phases:", phases)
print("Target h0:", Th0)
print("Saved /work/answer.npz and three paired EXECUTE inputs.")
