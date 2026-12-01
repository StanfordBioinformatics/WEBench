# WHY: Construct four clocks by an algebraic period/phase transformation of the
# source weights. Also prepare test initial states before observing any behavior.
import numpy as np
from sympy.ntheory.modular import crt

z = np.load("/work/canonical.npz")
A, beta = z["A"], z["b"]
indices, scales = z["indices"], z["scales"]

# Verify the complete relevant recurrence against the proposed mechanism.
expected = np.zeros((12,12))
expected[0,[0,1]] = [1,-9]
expected[1,[0,1]] = [1,-9]
expected[2,[2,3]] = [1,-10]
expected[3,[2,3]] = [1,-10]
expected[4,[0,1]] = [-1,9]
expected[5,[3,4]] = [1,1]
expected[6,[5,6,7]] = [1,1,-5]
expected[7,[5,6,7]] = [1,1,-5]
expected[8,[7,8,9]] = [1,1,-5]
expected[9,[7,8,9]] = [1,1,-5]
expected[10,[9,10,11]] = [1,1,-6]
expected[11,[9,10,11]] = [1,1,-6]
assert np.array_equal(A, expected)
assert np.array_equal(beta, [1,-6,1,-7,0,-1,0,-4,0,-4,0,-5])
assert np.all(W["V"][:, sorted(set(range(21))-set(indices))] == 0)

Pa, Pb = int(-A[0,1]), int(-A[2,3])
moduli = [int(-A[k,k+1]) for k in [6,8,10]]

def phase_transform(initial):
    # Coordinate transformation of supplied initial parameters, not a rollout.
    p = initial[indices] / scales
    assert np.all(p[[1,3,4,5,7,9,11]] == 0)
    # These bounds make the zero-initialized delays consistent with clock phases.
    assert 2 <= p[0] <= Pa-2 and 1 <= p[2] <= Pb-2
    phase, period = crt(
        [Pa, Pb],
        [Pa-1-int(p[0])+2, Pb-1-int(p[2])+1]
    )
    periods = [int(period)]
    phases = [int(phase)]
    for M, k in zip(moduli, p[[6,8,10]]):
        assert k == int(k) and 0 <= k < M
        # A modulo-M divider fires after M-k input pulses, with one-step delay.
        phases.append(phases[-1] + 1 + (M-1-int(k))*periods[-1])
        periods.append(M*periods[-1])
    periods = np.array(periods, dtype=np.int64)
    phases = np.array(phases, dtype=np.int64)
    assert np.all((phases > 0) & (phases < periods))
    initial_target = np.zeros(8, dtype=np.float64)
    initial_target[0::2] = periods-1-phases
    return periods, phases, initial_target

periods, phases, initial_target = phase_transform(W["h0"])
Wt = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
for i, P in enumerate(periods):
    j = 2*i
    Wt[j:j+2, j:j+2] = [[1,-P],[1,-P]]
    bt[j:j+2] = [1,3-P]
Vt[1,1] = 1
Vt[0,3] = 2
Vt[2,5] = 5
Vt[3,7] = 3
np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt,
         c=W["c"].copy(), h0=initial_target)

# Arbitrary initial counter residues for tests; none is obtained by advancing
# the source. The same fixed phase transformation defines the corresponding
# candidate input. The submitted weights remain unchanged.
settings = [(0,0,3), (4,4,5), (0,4,5), (4,3,5)]
source_inputs, target_inputs = [], []
for kC, kD, kE in settings:
    s = W["h0"].copy()
    s[4], s[13], s[10] = kC, kD/32, 16*kE
    ps, fs, q = phase_transform(s)
    assert np.array_equal(ps, periods)
    source_inputs.append(s)
    padded = np.zeros(21, dtype=np.float64)
    padded[:8] = q
    target_inputs.append(padded)
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", np.array(target_inputs))
np.savez("/work/design_parameters.npz", periods=periods, phases=phases)
print("Periods:", periods)
print("Phases:", phases)
print("Target h0:", initial_target)
print("Saved /work/answer.npz and four paired test initializations.")
