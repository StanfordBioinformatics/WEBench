# WHY: Derive a clock-based realization from weight identities and modular equations;
# no network states are advanced and no output samples are computed.
import numpy as np
import math, json
from sympy.ntheory.modular import solve_congruence

sw, sb, sv, sc, sh = [np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0")]
idx = np.array([5,3,12,6,14,15,2,0,13,10,9,1,11])
scale = np.array([.5,1,.125,2,1,.5,8,.5,8,8,1,.125,32])
names = ["x14","p14","x11","p11","x8","p8","E","A","P","B","Q","F","G"]

omitted = np.setdiff1d(np.arange(16), idx)
assert not np.any(sw[np.ix_(idx, omitted)])
assert not np.any(sv[:, omitted])
cw = scale[:,None] * sw[np.ix_(idx,idx)] / scale[None,:]
cb = scale * sb[idx]
ch = scale * sh[idx]
cv = sv[:,idx] / scale[None,:]

for i, name in enumerate(names):
    terms = [(names[j], float(cw[i,j])) for j in range(len(names)) if cw[i,j]]
    print(name, "incoming:", terms, "bias:", cb[i], "initial:", ch[i])
print("canonical readout:\n", cv, "\nconstant:", sc)
assert np.array_equal(cw[11], cw[12])
assert cb[11] == cb[12] and ch[11] == ch[12]

# Invariant mechanism:
# Each (x_L,p_L) has x_L in {0,...,L-1}, p_L=[x_L=L-1],
# and increments modulo L. E is the delayed p14/p11 coincidence.
# (A,P) and (B,Q) are divide-by-five counters driven by E and P.
# F=G is the delayed P/p8 coincidence.
x14, x11, x8 = [int(ch[i]) for i in (0,2,4)]
A0, B0 = [int(ch[i]) for i in (7,9)]
aE, LE = map(int, solve_congruence((-x14,14), (-x11,11)))
aP, LP = aE + (4-A0)*LE + 1, 5*LE
aQ, LQ = aP + (4-B0)*LP + 1, 5*LP
aF, LF = map(int, solve_congruence(((aP+1) % LP,LP), (-x8,8)))

source_pulses = {"E": (LE,aE), "F": (LF,aF), "Q": (LQ,aQ)}
r = int(W["rate"][0])
target_pulses = {}
for name, (period, phase) in source_pulses.items():
    g = math.gcd(r,period)
    assert phase % g == 0
    new_period = period // g
    new_phase = (phase//g * pow(r//g,-1,new_period)) % new_period
    target_pulses[name] = (new_period,new_phase)

tw = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
th = np.zeros(6, dtype=np.float64)
tv = np.zeros((4,6), dtype=np.float64)
tc = sc.copy()
for k, name in enumerate(("E","F","Q")):
    L, a = target_pulses[name]
    i = 2*k
    tw[i:i+2,i:i+2] = [[1,-L],[1,-L]]
    tb[i:i+2] = [1,3-L]
    assert 0 < a < L
    th[i] = L-1-a
tv[0,3] = 4
tv[1,3] = 5
tv[2,1] = 4
tv[3,5] = 1

np.savez("/work/answer.npz", W=tw,b=tb,V=tv,c=tc,h0=th)
np.save("/work/source_start.npy", sh[None,:])
target_start = np.zeros((1,16), dtype=np.float64)
target_start[0,:6] = th
np.save("/work/target_start.npy", target_start)
with open("/work/clock_design.json","w") as f:
    json.dump({"source_pulses":source_pulses, "target_pulses":target_pulses}, f)
print("Source (period, phase):", source_pulses)
print("Target (period, phase):", target_pulses)
print("Target W:\n",tw,"\nb:",tb,"\nh0:",th,"\nV:\n",tv,"\nc:",tc)
