# WHY: Verify normalized recurrence equations directly from weights, compose their
# clock parameters algebraically, and write the compressed network. No trajectory
# or network activation is computed.
import numpy as np
from sympy.ntheory.modular import solve_congruence

SW, sb, SV, sc, sh = [np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0")]

# Positive rescalings of the output-relevant source coordinates.
names = ["a", "A", "b", "B", "u", "g", "p", "x", "C", "d", "z", "D"]
idx = np.array([5, 19, 17, 16, 0, 7, 14, 1, 9, 13, 2, 3])
s = np.array([.5, .125, 4., .25, 16., 64., .125, .125, 1., .5, 4., 2.])
other = np.setdiff1d(np.arange(21), idx)
assert np.all(SW[np.ix_(idx, other)] == 0)
assert np.all(SV[:, other] == 0)
N = s[:, None] * SW[np.ix_(idx, idx)] / s[None, :]
nb = s * sb[idx]
nv = SV[:, idx] / s[None, :]
nh = s * sh[idx]

E = np.zeros((12, 12))
eb = np.zeros(12)
def row(i, terms, bias=0):
    for j, v in terms.items():
        E[i, j] = v
    eb[i] = bias
row(0, {0:1, 1:-14}, 1)
row(1, {0:1, 1:-14}, -11)
row(2, {2:1, 3:-9}, 1)
row(3, {2:1, 3:-9}, -6)
row(4, {3:1})
row(5, {4:1, 1:4}, -4)
row(6, {3:9, 2:-1})
row(7, {7:1, 8:-7, 4:1})
row(8, {7:1, 8:-7, 4:1}, -24)
row(9, {8:1})
row(10, {10:1, 11:-8, 9:1})
row(11, {10:1, 11:-8, 9:1}, -28)
assert np.array_equal(N, E)
assert np.array_equal(nb, eb)
expected_v = np.zeros((4, 12))
expected_v[0, 5] = 1
expected_v[1, 4] = .25
expected_v[2, 6] = 2
expected_v[3, 11] = .75
assert np.array_equal(nv, expected_v)
assert np.array_equal(sc, [0., -3., 2., -2.])
assert np.array_equal(nh, [3., 0., 3., 0., 0., 0., 0., 12., 0., 0., 12., 0.])

# Clock lemma:
# q+ = relu(q - P*e + 1), e+ = relu(q - P*e + 1 - L)
# with L >= P-2 and e0=0 has phase F=L+1-q0 and period P.
PA, PB = int(-N[0,1]), int(-N[2,3])
LA, LB = int(nb[0]-nb[1]), int(nb[2]-nb[3])
FA, FB = int(LA+1-nh[0]), int(LB+1-nh[2])
FU = FB + 1                         # explicit source delay u+ = B

# On b in {0,...,PB-1}, B=relu(b-(PB-2)):
# relu(PB*B-b)=B. Thus p=u, including their equal initial values.
assert LB == PB-2 and LA == PA-2
assert nh[4] == nh[6] == 0

# The detector g+ = relu(u+4*A-4) is the conjunction of binary pulses.
residue, PG = map(int, solve_congruence((FA, PA), (FU, PB)))
lower = max(FA, FU)
intersection_phase = residue + max(0, (lower-residue+PG-1)//PG)*PG
FG = intersection_phase + 1

# Event-counter composition lemma:
# q+ = relu(q-R*e+v), e+ = relu(q-R*e+v-L).
# For isolated unit pulses v with phase F and period P, the resulting
# pulse parameters are (F+1+(L-q0)*P, R*P), when L+1 >= R.
RC, RD = int(-N[7,8]), int(-N[10,11])
LC, LD = int(nb[7]-nb[8]), int(nb[10]-nb[11])
assert LC+1 >= RC and LD+1 >= RD
assert 0 <= nh[7] <= LC and 0 <= nh[10] <= LD
PC = RC * PB
FC = FU + 1 + int(LC-nh[7])*PB
PD = RD * PC
FD = FC + 2 + int(LD-nh[10])*PC  # d+ = C, then counter update

tw = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4, 8), dtype=np.float64)
th = np.zeros(8, dtype=np.float64)
tc = sc.copy()
clock_parameters = []
for q, period, phase in [(0, PG, FG), (2, PB, FU), (4, PD, FD)]:
    threshold = max(period-2, phase-1)
    tw[q:q+2, q:q+2] = [[1, -period], [1, -period]]
    tb[q:q+2] = [1, 1-threshold]
    th[q] = threshold+1-phase
    clock_parameters.append((q, period, phase, threshold))
tv[0, 1] = 1
tv[1, 3] = .25
tv[2, 3] = 2
tv[3, 5] = .75
np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=tc, h0=th)

# Predetermined probes change initial event-counter coordinates only.
# The corresponding target clock-coordinate shift follows the same algebraic
# composition formula. These are not states obtained by running either network.
probe_choices = [(96.,3.), (96.,5.), (96.,7.),
                 (192.,3.), (192.,7.), (144.,6.)]
source_inputs, target_inputs = [], []
for initial_h1, initial_h2 in probe_choices:
    hs = sh.copy()
    hs[1], hs[2] = initial_h1, initial_h2
    ht = np.zeros(21, dtype=np.float64)
    ht[:8] = th
    ht[4] += (initial_h1-sh[1])*.125*PB + (initial_h2-sh[2])*4*PC
    assert 0 <= initial_h1*.125 <= LC
    assert 0 <= initial_h2*4 <= LD
    source_inputs.append(hs)
    target_inputs.append(ht)
np.save("/work/source_probes.npy", np.array(source_inputs))
np.save("/work/target_probes.npy", np.array(target_inputs))
np.savez("/work/derivation.npz", N=N, b=nb, V=nv, h0=nh,
         clocks=np.array(clock_parameters), probes=np.array(probe_choices))
print("Normalized recurrence and output equations verified against source weights.")
print("Target clocks (coordinate, period, phase, threshold):", clock_parameters)
print("Target initial state:", th)
print("Wrote answer.npz and six analytically paired probe inputs.")
