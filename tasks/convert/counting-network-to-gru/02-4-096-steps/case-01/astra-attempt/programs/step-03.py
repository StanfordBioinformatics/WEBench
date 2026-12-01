# WHY: Verify the weight-derived decomposition and compile an analytic GRU; no network is run.
import numpy as np, json
S = dict(np.load("/work/source_weights.npz"))
A, U, b, Vs, cs = [S[k] for k in ("W","U","b","V","c")]

# Transition units, grouped by predecessor automaton state.
auto = [11,31,4,25, 12,8,35,16, 17,23,29,40, 22,46,45,39]
d = {i: 2*abs(U[i,0]) for i in auto}
groups = [[11,17,40,45], [4,8,22,23,25,31],
          [12,35,39], [16,29,46]]
amap = {s:i for i,s in enumerate(auto)}
for row, s in enumerate(auto):
    origin = row//4
    norm_rec = {j: A[s,j]*d[j]/d[s] for j in auto if A[s,j] != 0}
    assert norm_rec == {j:1.0 for j in groups[origin]}
    assert b[s]/d[s] == (-1.0 if origin < 3 else 0.0)
    assert A[s,21]*4/d[s] == (0.0 if origin < 3 else -1.0)
    other = set(np.flatnonzero(A[s])) - set(auto) - {21}
    assert not other

event_sources = groups[2] + groups[3]
event_weights = np.zeros(48)
for s in event_sources:
    event_weights[s] = 1/d[s]
# q = source h[32], p = 16*source h[1].
expected_q = event_weights.copy()
expected_q[32] = 1
expected_q[1] = -880
assert np.array_equal(A[32], expected_q) and b[32] == 0
assert np.array_equal(16*A[1], expected_q) and 16*b[1] == -54
# Q = source h[30]/16, P = source h[47]/2.
expected_Q = np.zeros(48)
expected_Q[30] = 1/16
expected_Q[1] = 16
expected_Q[47] = -88
assert np.array_equal(A[30]/16, expected_Q) and b[30] == 0
assert np.array_equal(A[47]/2, expected_Q) and b[47]/2 == -175
assert 4096//55 < 176

# Check normalized delay chains and output cancellations.
pos = [9,37,44,3,10,27]
neg = [18,34,6,7,38,0]
dp = [4, .125, 2, 8, .5, 4]
dn = [.5, 8, 8, 16, .0625, 16]
for chain, scale in [(pos,dp),(neg,dn)]:
    for j in range(1,6):
        assert list(np.flatnonzero(A[chain[j]])) == [chain[j-1]]
        assert A[chain[j],chain[j-1]]*scale[j-1] == scale[j]
assert np.array_equal(Vs[:,27]*4, -Vs[:,0]*16)
assert np.array_equal(Vs[:,13]*8, -Vs[:,2]*8)
assert np.array_equal(Vs[:,5]*8, -Vs[:,28])
assert np.array_equal(Vs[:,36]*.5, -Vs[:,42]*8)
assert np.array_equal(Vs[:,5]*8, Vs[:,36]*.5)
assert np.array_equal(Vs[:,14], -Vs[:,26]*16)
assert np.array_equal(Vs[:,15]/8, -Vs[:,33]/8)
assert np.array_equal(Vs[:,14], Vs[:,15]/8)

H = 48
K = 128.0                   # Gate margin >=64 gives exact float64 saturation.
B = 32.0                    # tanh(B) rounds to 1.
scale = 2.0**-16
Wi = np.zeros((3*H,3))
Wh = np.zeros((3*H,H))
bi = np.zeros(3*H)
bh = np.zeros(3*H)
V = np.zeros((4,H))
c = cs.copy()
# Default reset=1 and update=0.
bi[:H] = 64.0
bi[H:2*H] = -64.0

const, start = 16,17
low = list(range(18,22))      # Implicit zero + explicit states 1..4.
high = list(range(22,32))     # Implicit zero + explicit states 1..10.
pulse = 32
delay = list(range(33,39))
gated, first_hold, counter_hold = 39,40,41
event = np.zeros(H)
for s in event_sources:
    event[amap[s]] = 1.0

# The automaton's ReLU transition predicates have a 1/2 threshold margin.
for i,s in enumerate(auto):
    Wi[i] = K*U[s]/d[s]
    for sj in auto:
        Wh[i,amap[sj]] = K*A[s,sj]*d[sj]/d[s]
    Wh[i,const] = K*A[s,21]*4/d[s]
    bi[i] = K*(b[s]/d[s]-.5)
    bh[2*H+i] = B
    V[:,i] = Vs[:,s]*d[s]

# Startup constant and pulse.
bi[2*H+const] = B
bi[start] = K*.5
Wh[start,const] = -K
bh[2*H+start] = B

# A mixed-radix 5 x 11 counter. Its update gate holds between ticks.
for cells, extra_tick in [(low,None), (high,low[-1])]:
    for j,i in enumerate(cells):
        Wh[H+i] = -K*event
        bi[H+i] = K*(.5 if extra_tick is None else 1.5)
        if extra_tick is not None:
            Wh[H+i,extra_tick] -= K
        if j == 0:
            bi[2*H+i] = B
            Wh[2*H+i,cells] = -B
        else:
            Wh[2*H+i,cells[j-1]] = B

# Pulse when the old counter is 54 and an event arrives.
Wh[pulse] = K*event
Wh[pulse,low[-1]] += K
Wh[pulse,high[-1]] += K
bi[pulse] = -2.5*K
bh[2*H+pulse] = B
V[:,pulse] = Vs[:,1]/16

# Signed analogue delay, with small tanh arguments.
Wi[2*H+delay[0],2] = scale
for i,prev in zip(delay[1:],delay[:-1]):
    Wh[2*H+i,prev] = 1.0
V[:,delay[-1]] = Vs[:,27]*4/scale

# Automaton-gated sixth delay.
bi[gated] = -.5*K
for s in groups[0]+groups[2]:
    Wh[gated,amap[s]] = K
Wh[2*H+gated,delay[-1]] = 1.0
V[:,gated] = Vs[:,13]*8/scale

# Exact update-gate holds: startup sample and counter-triggered sample.
for i,trigger,src,out in [
    (first_hold,start,delay[0],Vs[:,5]*8),
    (counter_hold,pulse,delay[4],Vs[:,14])
]:
    bi[H+i] = .5*K
    Wh[H+i,trigger] = -K
    Wh[2*H+i,src] = 1.0
    V[:,i] = out/scale

candidate = dict(W_ih=Wi, W_hh=Wh, b_ih=bi, b_hh=bh, V=V, c=c)
for a in candidate.values():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.abs(a).max() <= 2**20
np.savez("/work/answer.npz", **candidate)
meta = dict(auto=auto, groups=groups, low=low, high=high, pulse=pulse,
            const=const, start=start, delay=delay, gated=gated,
            first_hold=first_hold, counter_hold=counter_hold, scale=scale)
with open("/work/design.json","w") as f:
    json.dump(meta,f,indent=2)
print("Verified normalized transition and counter equations.")
print("Wrote /work/answer.npz; maximum entry:",
      max(float(np.abs(a).max()) for a in candidate.values()))
print("Used units: 42; remaining 6 identically zero.")
print("Automaton output weights:\n",V[:,:16])
print("Analogue scale:",scale)
