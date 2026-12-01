# WHY: Check exact normalized weight equations, certify a finite-horizon event-count
# bound, and write the compressed network. No recurrence is executed.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, h0 = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))
idx = np.array([0,5,7,21,6,19,16,14,2,9,1,20,10,18,12,8,13])
sc = np.array([16,1/8,1,1/16,4,4,1/8,16,1/4,16,2,32,1/16,1/4,1/2,1,1/32])
names = ["a","pa","ea","bclock","pb","eb","q","u","r","d",
         "x","s","g","j","v","k","l"]
An = sc[:,None] * A[np.ix_(idx,idx)] / sc[None,:]
bn = sc*b[idx]
Vn = V[:,idx]/sc[None,:]
hn = sc*h0[idx]

expected = np.zeros((17,17))
ebias = np.zeros(17)
def row(i, terms, bias=0):
    for j, val in terms.items():
        expected[i,j] = val
    ebias[i] = bias
row(0, {0:1, 1:-12}, 1)
row(1, {0:1, 1:-12}, -9)
row(2, {0:-1, 1:12})
row(3, {3:1, 4:-13}, 1)
row(4, {3:1, 4:-13}, -10)
row(5, {3:-1, 4:13})
row(6, {2:1, 5:1}, -1)
row(7, {7:1, 8:-8, 6:1})
row(8, {7:1, 8:-8, 6:1}, -7)
row(9, {8:1})
row(10, {10:1, 11:-6, 9:1})
row(11, {10:1, 11:-6, 9:1}, -5)
row(12, {1:1, 11:1}, -1)
row(13, {13:1, 14:-6, 12:1})
row(14, {13:1, 14:-6, 12:1}, -5)
row(15, {15:1, 16:-7, 14:1})
row(16, {15:1, 16:-7, 14:1}, -6)
ev = np.zeros((4,17))
ev[0,9], ev[1,16], ev[2,8], ev[3,6] = 2,3,5,5
assert np.array_equal(An, expected)
assert np.array_equal(bn, ebias)
assert np.array_equal(Vn, ev)
outside = sorted(set(range(22))-set(idx))
assert not np.any(A[np.ix_(idx, outside)])
assert not np.any(V[:,outside])
print("All normalized recurrence and readout weight identities verified.")
print("Normalized supplied initialization:", dict(zip(names, hn)))

# Invariants: a=0,...,11, pa=[a-10]+, ea=1_{a=0};
# bclock=0,...,12, pb=[bclock-11]+, eb=1_{bclock=0}.
# Thus q has at most one pulse per 156 steps.
# u'=u+q-8r, r=[u-7]+, 0<=u<=8 gives 8*sum(r)<=u_initial+sum(q).
N = int(W["check_steps"][0])
phase, period = map(int, crt([12,13], [int(hn[0]),int(hn[3])]))
q_bound = (N+1+period-1)//period
r_bound = (int(hn[7])+q_bound)//8
x_bound = hn[10]+r_bound
assert hn[8] == hn[9] == hn[11] == 0
assert x_bound <= 5
# Therefore s=0, g=[pa+s-1]+=0; j and k stay below their pulse thresholds.
assert hn[14] == hn[16] == 0
assert 0 <= hn[13] <= 5 and 0 <= hn[15] <= 6
print("Horizon-wide bounds: q pulse count <=", q_bound,
      "; r/d pulse count <=", r_bound, "; x <=", x_bound)
print("These bounds certify l=0 throughout the graded horizon.")

# Target order: fused clock z, q, accumulator u, pulse r, delayed pulse d, unused.
T = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
T[0,:2] = [1,-period]
tb[0] = 1
T[1,:2] = [1,-period]
tb[1] = 2-period
T[2,1:4] = [1,1,-8]
T[3,1:4] = [1,1,-8]
tb[3] = -7
T[4,3] = 1
TV = np.zeros((4,6), dtype=np.float64)
TV[0,4], TV[2,3], TV[3,1] = 2,5,5
z0 = (phase-2)%period+1
th = np.array([z0,hn[6],hn[7],hn[8],hn[9],0], dtype=np.float64)
np.savez("/work/answer.npz", W=T, b=tb, V=TV, c=c.copy(), h0=th)

# Prepare required initialization plus a diagnostic accumulator preload.
si = np.repeat(h0[None,:], 2, axis=0)
ti = np.zeros((2,22), dtype=np.float64)
ti[:,:6] = th
si[1,14] = 7/16
ti[1,2] = 7
assert hn[10]+(7+q_bound)//8 <= 5
np.save("/work/source_inputs.npy", si)
np.save("/work/target_inputs.npy", ti)
print("CRT phase:", phase, "period:", period, "target h0:", th)
print("Saved /work/answer.npz")
