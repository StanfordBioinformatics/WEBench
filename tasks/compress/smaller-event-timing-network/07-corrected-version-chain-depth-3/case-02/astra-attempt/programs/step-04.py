# WHY: Construct weights analytically from counter and coincidence identities, without evaluating any network recurrence.
import numpy as np
from sympy.ntheory.modular import crt
import json

N = np.load("/work/normalized_source.npz")
A, zbase, S, C = N["W"], N["h0"], N["scales"], N["V"]

def coincidence(p, a, q, b):
    result = crt([int(p), int(q)], [int(a), int(b)], check=True)
    assert result is not None
    phase, period = map(int, result)
    return period, phase

def divide_events(period, phase, modulus, initial_count):
    # Generic event-counter identity: select each modulus-th input event,
    # accounting for the initial residual count and one update of latency.
    m, r = int(modulus), int(initial_count)
    assert 0 <= r < m
    return m * period, phase + 1 + (m - 1 - r) * period

def phase_coordinates(z):
    p8, p6, p10 = int(-A[7,14]), int(-A[9,23]), int(-A[17,18])
    # Reset detectors, followed by a one-step coincidence gate.
    pa, fa = coincidence(p8, p8-int(z[7]), p6, p6-int(z[9]))
    fa += 1
    pc, fc = divide_events(pa, fa, -A[10,5], z[10])
    pg, fg = coincidence(pc, fc, p10, p10-1-int(z[17]))
    fg += 1
    pd, fd = divide_events(pg, fg, -A[16,19], z[16])
    pb, fb = pd, fd + 1
    pe, fe = divide_events(pb, fb, -A[1,12], z[1])
    periods = np.array([pa, pb, pe, pd], dtype=np.int64)
    phases = np.array([fa, fb, fe, fd], dtype=np.int64)
    assert np.all((phases > 0) & (phases < periods))
    initial = np.zeros(8, dtype=np.float64)
    initial[0::2] = periods - 1 - phases
    return periods, phases, initial

periods, phases, initial = phase_coordinates(zbase)
target_W = np.zeros((8,8), dtype=np.float64)
target_b = np.zeros(8, dtype=np.float64)
target_V = np.zeros((4,8), dtype=np.float64)
for j, p in enumerate(periods):
    q, e = 2*j, 2*j+1
    target_W[q,q] = target_W[e,q] = 1
    target_W[q,e] = target_W[e,e] = -int(p)
    target_b[q], target_b[e] = 1, 3-int(p)
    source_readout_unit = [11,22,12,19][j]
    target_V[j,e] = C[j,source_readout_unit]

np.savez("/work/answer.npz",
         W=target_W, b=target_b, V=target_V,
         c=N["c"].copy(), h0=initial)

# Prepare a second chosen initial condition using the same phase-coordinate
# design. This is not a state obtained by advancing either network.
ztest = zbase.copy()
ztest[10] = int(-A[10,5])-1
ztest[16] = int(-A[16,19])-1
ztest[1] = int(-A[1,12])-1
test_periods, test_phases, test_initial = phase_coordinates(ztest)
assert np.array_equal(periods, test_periods)

source_inputs = np.stack([W["h0"], ztest*S])
target_inputs = np.zeros((2,24), dtype=np.float64)
target_inputs[0,:8] = initial
target_inputs[1,:8] = test_initial
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

print("Constructed periods:", periods)
print("Constructed phases:", phases)
print("Target h0:", initial)
print("Alternative-start phases:", test_phases)
print("Maximum submitted entry magnitude:",
      max(np.max(np.abs(x)) for x in
          [target_W, target_b, target_V, N["c"], initial]))
with open("/work/design.json", "w") as f:
    json.dump({"periods": periods.tolist(), "phases": phases.tolist(),
               "alternative_phases": test_phases.tolist()}, f)
