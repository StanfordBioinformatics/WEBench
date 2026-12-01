# WHY: Synthesize the target from exact coordinate changes, counter periods,
# and modular clock re-phasing; also prepare independent validation inputs.
import numpy as np
import math, json
from sympy.ntheory.modular import crt

SW, sb, SV = (np.asarray(W[k]) for k in ("W", "b", "V"))
sc, sh0 = (np.asarray(W[k]) for k in ("c", "h0"))

# z = D h is an exact positive diagonal change of coordinates.
D = np.ones(17, dtype=np.float64)
for i, d in {13: .5, 15: 1, 16: 16, 8: 32, 2: 1/32,
             7: 32, 3: 1/8, 9: 1/32, 6: 16, 11: 4,
             5: 1/4, 12: 1}.items():
    D[i] = d
M = D[:, None] * SW / D[None, :]
beta = D * sb

def require_row(i, terms, bias):
    row = np.zeros(17)
    for j, v in terms.items():
        row[j] = v
    assert np.array_equal(M[i], row)
    assert beta[i] == bias

# Primitive clocks: x+ = [x + 1 - Pq]+, q+ = [x - Pq + 3-P]+.
require_row(13, {13: 1, 15: -11}, 1)
require_row(15, {13: 1, 15: -11}, -8)
require_row(16, {16: 1, 8: -9}, 1)
require_row(8, {16: 1, 8: -9}, -6)
# Coincidence and the two sparse-event counters.
require_row(2, {15: 1, 8: 1}, -1)
require_row(7, {7: 1, 2: 1, 3: -7}, 0)
require_row(3, {7: 1, 2: 1, 3: -7}, -6)
require_row(9, {3: 1}, 0)
require_row(6, {6: 1, 9: 1, 11: -7}, 0)
require_row(11, {6: 1, 9: 1, 11: -7}, -6)
require_row(5, {11: 1}, 0)
require_row(12, {5: 1}, 0)
expected_readout = np.zeros((4, 17))
expected_readout[0, 11] = 1
expected_readout[1, 12] = 2
expected_readout[2, 5] = 5
expected_readout[3, 3] = 2
assert np.array_equal(SV / D[None, :], expected_readout)

PA, PB = int(-M[13, 15]), int(-M[16, 8])
K1, K2 = int(-M[7, 3]), int(-M[6, 11])
BASE = math.lcm(PA, PB)
P1, P2 = K1 * BASE, K2 * K1 * BASE
periods = [P2, P2, P2, P1]
rate = int(W["rate"][0])

def synthesize_initial(initial):
    # Static parameter conversion, CRT, and event-count arithmetic only.
    z = D * initial
    assert z[15] == max(z[13] - (PA - 2), 0)
    assert z[8] == max(z[16] - (PB - 2), 0)
    assert np.all(z[[2, 3, 9, 11, 5, 12]] == 0)
    assert 0 <= z[7] < K1 and 0 <= z[6] < K2
    residue_a = (PA - 1 - int(z[13])) % PA
    residue_b = (PB - 1 - int(z[16])) % PB
    coincidence = int(crt([PA, PB], [residue_a, residue_b])[0])
    first_p = coincidence + (K1 - int(z[7]) - 1) * BASE + 2
    first_q = first_p + (K2 - int(z[6]) - 1) * P1 + 2
    source_first = [first_q, first_q + 2, first_q + 1, first_p]
    assert all(0 < f < p for f, p in zip(source_first, periods))
    target_first = [
        (f * pow(rate, -1, p)) % p
        for f, p in zip(source_first, periods)
    ]
    h = np.zeros(8, dtype=np.float64)
    for j, (p, f) in enumerate(zip(periods, target_first)):
        h[2*j] = p - 1 - f
        h[2*j+1] = float(f == 0)
    return h, {"source_first": source_first,
               "target_first": target_first, "periods": periods}

TW = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
for j, (p, gain) in enumerate(zip(periods, [1, 2, 5, 2])):
    a, q = 2*j, 2*j+1
    TW[a, a], TW[a, q] = 1, -p
    TW[q, a], TW[q, q] = 1, -p
    tb[a], tb[q] = 1, 3-p
    TV[j, q] = gain
th0, main_meta = synthesize_initial(sh0)
np.savez("/work/answer.npz", W=TW, b=tb, V=TV,
         c=sc.copy(), h0=th0)

# Chosen validation states exercise both parities and all four readouts.
# These are specified initial states, not states obtained by rolling out.
source_inputs = [sh0.copy()]
for primitive_phase in (0, 1):
    s = sh0.copy()
    s[13] = (PA - 1 - primitive_phase) / D[13]
    s[15] = float(primitive_phase == 0) / D[15]
    s[16] = (PB - 1 - primitive_phase) / D[16]
    s[8] = float(primitive_phase == 0) / D[8]
    s[7] = (K1 - 1) / D[7]
    s[6] = (K2 - 1) / D[6]
    source_inputs.append(s)

target_inputs, metadata = [], []
for s in source_inputs:
    h, meta = synthesize_initial(s)
    row = np.zeros(17, dtype=np.float64)
    row[:8] = h
    target_inputs.append(row)
    metadata.append(meta)
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", np.array(target_inputs))
with open("/work/design.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("Verified all normalized mechanism coefficients.")
print("Main synthesis parameters:", main_meta)
print("Target W:\n", TW)
print("Target b:", tb)
print("Target V:\n", TV)
print("Target c:", sc)
print("Target h0:", th0)
print("Saved answer and three paired validation inputs.")
