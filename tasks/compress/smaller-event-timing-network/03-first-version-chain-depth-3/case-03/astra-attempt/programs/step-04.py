# WHY: Check the corrected normalized equations against the source weights and
# compose event periods/phases symbolically into an eight-unit network.
# This is an algebraic transformation, not trajectory evaluation or fitting.
import numpy as np
from sympy.ntheory.modular import solve_congruence

SW, sb, SV, sc, sh = [np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0")]
names = ["a","A","b","B","c","C","p","v","q","Q","u","g","r","R","d","s","S"]
idx = np.array([5,19,17,16,10,11,14,20,8,15,0,7,1,9,13,2,3])
scale = np.array([.5,.125,4,.25,8,1/32,1/8,16,16,1/16,4,16,1/32,1/4,1/8,1,.5])
other = np.setdiff1d(np.arange(21), idx)
assert np.all(SW[np.ix_(idx, other)] == 0)
assert np.all(SV[:, other] == 0)
N = scale[:,None]*SW[np.ix_(idx,idx)]/scale[None,:]
nb = scale*sb[idx]
nv = SV[:,idx]/scale[None,:]
nh = scale*sh[idx]

E = np.zeros((17,17))
eb = np.zeros(17)
def row(i, terms, bias=0):
    for j, v in terms.items():
        E[i,j] = v
    eb[i] = bias
row(0, {0:1,1:-14}, 1)
row(1, {0:1,1:-14}, -11)
row(2, {2:1,3:-9}, 1)
row(3, {2:1,3:-9}, -6)
row(4, {4:1,5:-12}, 1)
row(5, {4:1,5:-12}, -9)
row(6, {3:9,2:-1})
row(7, {5:1,6:1}, -1)
row(8, {8:1,9:-5,7:1})
row(9, {8:1,9:-5,7:1}, -4)
row(10, {9:1})
row(11, {10:1,1:1}, -1)
row(12, {12:1,13:-7,10:1})
row(13, {12:1,13:-7,10:1}, -6)
row(14, {13:1})
row(15, {15:1,16:-8,14:1})
row(16, {15:1,16:-8,14:1}, -7)
assert np.array_equal(N,E)
assert np.array_equal(nb,eb)
ev = np.zeros((4,17))
ev[0,11], ev[1,10], ev[2,14], ev[3,16] = 4,1,2,3
assert np.array_equal(nv,ev)
assert np.array_equal(sc, [0.,-3.,2.,-2.])
assert np.array_equal(nh, [3,0,3,0,8,0,0,0,3,0,0,0,3,0,0,3,0])

# Symbolic clock identities:
# 1. Uniform clock:
#    q+ = relu(q-P*e+1), e+ = relu(q-P*e+1-L).
#    For L >= P-2, phase F=L+1-q0 and period P.
# 2. Event counter:
#    q+ = relu(q-R*e+v), e+ = relu(q-R*e+v-L).
#    Isolated unit-pulse drive (F,P) gives (F+1+(L-q0)*P, R*P),
#    provided L+1 >= R and 0 <= q0 <= L.
# 3. A delay adds one to phase. A binary ReLU AND intersects two
#    arithmetic progressions; solve_congruence gives that intersection.
def conjunction(f1, p1, f2, p2):
    sol = solve_congruence((int(f1),int(p1)), (int(f2),int(p2)))
    assert sol is not None
    residue, period = map(int,sol)
    lower = max(f1,f2)
    phase = residue + max(0,(lower-residue+period-1)//period)*period
    return phase, period

PA, PB, PC = [int(-N[i,i+1]) for i in (0,2,4)]
LA, LB, LC = [int(nb[i]-nb[i+1]) for i in (0,2,4)]
assert (LA,LB,LC) == (PA-2,PB-2,PC-2)
FA, FB, FC = [int(L+1-nh[i]) for L,i in ((LA,0),(LB,2),(LC,4))]

# The base-B invariant B=relu(b-(PB-2)), b in {0,...,PB-1},
# gives relu(PB*B-b)=B. Thus p is a one-step delay of B.
FP = FB+1
FV, PV = conjunction(FC,PC,FP,PB)
FV += 1

Rq, Rr, Rs = [int(-N[i,i+1]) for i in (8,12,15)]
Lq, Lr, Ls = [int(nb[i]-nb[i+1]) for i in (8,12,15)]
for i,L,R in ((8,Lq,Rq),(12,Lr,Rr),(15,Ls,Rs)):
    assert L+1 >= R and 0 <= nh[i] <= L and nh[i+1] == 0
assert PV >= 2

FQ, PQ = FV+1+int(Lq-nh[8])*PV, Rq*PV
FU, PU = FQ+1, PQ
FG, PG = conjunction(FU,PU,FA,PA)
FG += 1
FR, PR = FU+1+int(Lr-nh[12])*PU, Rr*PU
FD, PD = FR+1, PR
FS, PS = FD+1+int(Ls-nh[15])*PD, Rs*PD

periods = [PG,PU,PD,PS]
phases = [FG,FU,FD,FS]
tw = np.zeros((8,8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4,8), dtype=np.float64)
th = np.zeros(8, dtype=np.float64)
thresholds = []
for j,(period,phase,amplitude) in enumerate(zip(periods,phases,[4,1,2,3])):
    q = 2*j
    L = max(period-2,phase-1)
    thresholds.append(L)
    tw[q:q+2,q:q+2] = [[1,-period],[1,-period]]
    tb[q:q+2] = [1,1-L]
    th[q] = L+1-phase
    tv[j,q+1] = amplitude
np.savez("/work/answer.npz", W=tw,b=tb,V=tv,c=sc.copy(),h0=th)

# Predetermined probes vary the two last source counters' initial coordinates.
# Their target-coordinate mapping follows the phase-composition identity above.
probe_choices = [(3,3),(3,7),(6,7),(5,7),(0,0),(0,7),(6,0),(2,7)]
source_inputs, target_inputs = [], []
for r0,s0 in probe_choices:
    assert 0 <= r0 <= Lr and 0 <= s0 <= Ls
    hs = sh.copy()
    hs[1], hs[2] = 32*r0, s0
    ht = np.zeros(21, dtype=np.float64)
    ht[:8] = th
    ht[4] += (r0-nh[12])*PU
    ht[6] += (r0-nh[12])*PU + (s0-nh[15])*PD
    assert 0 <= ht[4] <= thresholds[2]
    assert 0 <= ht[6] <= thresholds[3]
    source_inputs.append(hs)
    target_inputs.append(ht)
np.save("/work/source_probes.npy", np.array(source_inputs))
np.save("/work/target_probes.npy", np.array(target_inputs))
np.savez("/work/derivation.npz", N=N,b=nb,V=nv,h0=nh,
         periods=periods,phases=phases,thresholds=thresholds,
         probes=np.array(probe_choices))
print("All normalized recurrence and output equations verified.")
print("Output clock periods:", periods)
print("Output clock phase parameters:", phases)
print("Target h0:", th)
print("Wrote /work/answer.npz and eight paired probes.")
