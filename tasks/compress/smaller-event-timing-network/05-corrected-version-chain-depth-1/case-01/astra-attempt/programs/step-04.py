# WHY: Synthesize the target from verified normalized weight equations and
# modular phase parameters. No outputs or hidden trajectories are computed.
import numpy as np
from sympy.ntheory.modular import crt

sw, sb, sv, sc, sh = (np.asarray(W[k]) for k in ("W","b","V","c","h0"))
scale = np.array([4,1/8,1/8,2,4,1/16,1,16,2,1/2,1,16,1/4,1/32,2],
                 dtype=np.float64)
nw = scale[:,None] * sw / scale[None,:]
nb, nv = scale*sb, sv/scale[None,:]
equations = [
    ({8:-1,13:13},0), ({9:1},0), ({11:1,2:-10},-7),
    ({2:10,11:-1},0), ({7:9,12:-1},0),
    ({5:1,6:-6,14:1},0), ({5:1,6:-6,14:1},-5),
    ({12:1,7:-9},-6), ({8:1,13:-13},1),
    ({10:1,13:1},-1), ({14:1},0),
    ({11:1,2:-10},1), ({12:1,7:-9},1),
    ({8:1,13:-13},-10), ({2:1,4:1},-1),
]
ew, eb = np.zeros((15,15)), np.zeros(15)
for i,(terms,bias) in enumerate(equations):
    for j,coefficient in terms.items():
        ew[i,j] = coefficient
    eb[i] = bias
assert np.array_equal(nw, ew)
assert np.array_equal(nb, eb)
ev = np.zeros((4,15))
for row,col,amplitude in [(0,14,5),(1,6,3),(2,1,3),(3,9,5)]:
    ev[row,col] = amplitude
assert np.array_equal(nv, ev)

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

    # Clock pulses and reset pulses are modular predicates.
    a_res = (PA-1-A0) % PA
    b_reset_res = (-B0) % PB
    ab_res, L = combine([PA,PB], [a_res,b_reset_res])
    e_res = (ab_res+1) % L
    d_res = (e_res+1) % L

    # The accumulator counts K input events, with its supplied initial count.
    s_period = K*L
    s_res = (e_res+(K-z0-1)*L+1) % s_period

    # Coincidence followed by one delay gives f, and another gives g.
    c_res = (PC-1-C0) % PC
    dc_res, coincidence_period = combine([L,PC], [d_res,c_res])
    f_res = (dc_res+1) % coincidence_period
    g_res = (dc_res+2) % coincidence_period
    periods = np.array([L,s_period,coincidence_period,coincidence_period],
                       dtype=np.int64)
    residues = np.array([e_res,s_res,g_res,f_res], dtype=np.int64)
    assert np.all(residues != 0) and d_res != 0
    phases = (periods-1-residues) % periods

    target_initial = np.zeros(8, dtype=np.float64)
    target_initial[0::2] = phases
    assert np.all(phases < periods-1)
    return periods, target_initial

periods, target_h0 = synthesize_initial_state(sh)
tw = np.zeros((8,8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4,8), dtype=np.float64)
amplitudes = [nv[0,14], nv[1,6], nv[2,1], nv[3,9]]
for j,P in enumerate(periods):
    x,p = 2*j,2*j+1
    tw[x,x] = tw[p,x] = 1
    tw[x,p] = tw[p,p] = -int(P)
    tb[x],tb[p] = 1,-(int(P)-2)
    tv[j,p] = amplitudes[j]

np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=sc.copy(), h0=target_h0)

# A second, independently specified initial phase tests the rare conjunction.
alternate_source = sh.copy()
alternate_source[8] -= 0.5
alternate_periods, alternate_target = synthesize_initial_state(alternate_source)
assert np.array_equal(periods, alternate_periods)
np.save("/work/source_inputs.npy", np.stack([sh,alternate_source]))
target_inputs = np.zeros((2,15), dtype=np.float64)
target_inputs[0,:8],target_inputs[1,:8] = target_h0,alternate_target
np.save("/work/target_inputs.npy", target_inputs)

print("All normalized recurrence and readout weight identities verified.")
print("Target periods:", periods.tolist())
print("Target h0:", target_h0.tolist())
print("Target output amplitudes:", amplitudes)
print("Saved /work/answer.npz and paired verification inputs.")
