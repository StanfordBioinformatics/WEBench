# WHY: Normalize the source equations and synthesize four two-unit clocks
# using modular phase arithmetic; no network is executed.
import numpy as np
from sympy.ntheory.modular import crt

sw, sb, sv, sc, sh = (np.asarray(W[k]) for k in ("W","b","V","c","h0"))
scale = np.array([4, 1/8, 1/8, 2, 4, 1/16, 1, 16,
                  2, 1/2, 1, 16, 1/4, 1/32, 2], dtype=np.float64)
nw = scale[:, None] * sw / scale[None, :]
nb = scale * sb
nv = sv / scale[None, :]
nh = scale * sh

# Check the normalized equations against the stated symbolic mechanism.
# Names: Creset,g,a,Areset,Breset,z,s,b,C,f,d,A,B,c,e.
names = ["Creset","g","a","Areset","Breset","z","s","b",
         "C","f","d","A","B","c","e"]
equations = [
    ({8:-1,13:13},0),
    ({9:1},0),
    ({11:1,2:-10},-7),
    ({2:10,11:-1},0),
    ({7:9,12:-1},0),
    ({5:1,6:-6,14:1},0),
    ({5:1,6:-6,14:1},-5),
    ({12:1,7:-9},-6),
    ({8:1,13:-13},1),
    ({10:1,13:1},-1),
    ({14:1},0),
    ({11:1,2:-10},1),
    ({12:1,7:-9},1),
    ({8:1,13:-13},-10),
    ({2:1,4:1},-1),
]
expected_w = np.zeros((15,15))
expected_b = np.zeros(15)
for i, (terms, bias) in enumerate(equations):
    for j, coefficient in terms.items():
        expected_w[i,j] = coefficient
    expected_b[i] = bias
assert np.array_equal(nw, expected_w)
assert np.array_equal(nb, expected_b)
expected_v = np.zeros((4,15))
expected_v[0,14] = 5
expected_v[1,6] = 3
expected_v[2,1] = 3
expected_v[3,10] = 2.5
assert np.array_equal(nv, expected_v)

for i, (terms, bias) in enumerate(equations):
    expression = " + ".join(f"{v:g}*{names[j]}" for j,v in terms.items())
    print(f"{names[i]}' = relu({expression} + {bias:g})")

# Oscillator invariant:
# x'=relu(x-P*p+1), p'=relu(x-P*p-(P-2)).
# On integer x in [0,P-1], p=relu(x-(P-2)), this advances
# x modulo P and p indicates the final phase.
PA, PB, PC = [int(-nw[i,j]) for i,j in [(11,2),(12,7),(8,13)]]
K = int(-nw[5,6])

def combine(periods, residues):
    result = crt(periods, residues)
    assert result is not None
    return int(result[0]), int(result[1])

def synthesize_initial_state(source_initial):
    initial = scale * source_initial
    assert all(initial[i] == 0 for i in [0,1,2,3,4,6,7,9,10,13,14])
    A0, B0, C0, z0 = [int(initial[i]) for i in [11,12,8,5]]
    assert 0 <= A0 < PA-1 and 0 < B0 < PB-1
    assert 0 <= C0 < PC-1 and 0 <= z0 < K

    # Residues are parameters of the symbolic pulse streams, not a rollout.
    a_res = (PA-1-A0) % PA
    b_reset_res = (-B0) % PB
    coincidence, L = combine([PA, PB], [a_res, b_reset_res])
    e_res = (coincidence + 1) % L
    d_res = (e_res + 1) % L
    s_period = K * L
    s_res = (e_res + (K-z0-1)*L + 1) % s_period
    c_res = (PC-1-C0) % PC
    conjunction, g_period = combine([L, PC], [d_res, c_res])
    g_res = (conjunction + 2) % g_period

    periods = np.array([L, s_period, g_period, L], dtype=np.int64)
    residues = np.array([e_res, s_res, g_res, d_res], dtype=np.int64)
    assert np.all(residues != 0)
    # Initial delay registers agree with the periodic extension.
    assert (conjunction + 1) % g_period != 0
    phases = (periods - 1 - residues) % periods
    initial_target = np.zeros(8, dtype=np.float64)
    initial_target[0::2] = phases
    assert np.all(phases < periods-1)
    return periods, initial_target

periods, target_h0 = synthesize_initial_state(sh)
tw = np.zeros((8,8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4,8), dtype=np.float64)
amplitudes = [nv[0,14], nv[1,6], nv[2,1], nv[3,10]]
for j, P in enumerate(periods):
    x, p = 2*j, 2*j+1
    tw[x,x] = tw[p,x] = 1
    tw[x,p] = tw[p,p] = -int(P)
    tb[x] = 1
    tb[p] = -(int(P)-2)
    tv[j,p] = amplitudes[j]
np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=sc.copy(), h0=target_h0)

# Predesign a second test input by changing only the third clock's
# initial phase. Its corresponding target input uses the same synthesis.
# This exercises the rare conjunction within EXECUTE's 1024-step window.
alternate_source = sh.copy()
alternate_source[8] -= 0.5
alternate_periods, alternate_target = synthesize_initial_state(alternate_source)
assert np.array_equal(periods, alternate_periods)
source_inputs = np.stack([sh, alternate_source])
target_inputs = np.zeros((2,15), dtype=np.float64)
target_inputs[0,:8] = target_h0
target_inputs[1,:8] = alternate_target
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

print("Normalized weight identities verified.")
print("Target periods:", periods)
print("Target h0:", target_h0)
print("Saved /work/answer.npz and two paired verification inputs.")
