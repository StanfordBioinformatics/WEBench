# WHY: Algebraically normalize the source equations and construct equivalent periodic
# pulse generators from clock/divider identities. This does not execute a network.
import numpy as np
from sympy.ntheory.modular import crt

s = np.load("/work/source_weights.npz")
idx = np.array([0,14,8,15,20,3,6,1,12,18,5,10])
scale = np.array([1/8,1,1,32,1/4,4,1,1/2,8,2,32,4], dtype=np.float64)
names = ["a","pa","b","pb","u","q1","p1","q2","p2","v","q3","p3"]
outside = sorted(set(range(21)) - set(idx))
assert not np.any(s["W"][np.ix_(idx, outside)])
assert not np.any(s["V"][:, outside])

A = scale[:,None] * s["W"][np.ix_(idx,idx)] / scale[None,:]
bias = scale * s["b"][idx]
initial = scale * s["h0"][idx]
readout = s["V"][:,idx] / scale[None,:]

# Verify the exact normalized structural identities.
expected = np.zeros((12,12))
expected[0,[0,1]] = [1,-9]
expected[1,[0,1]] = [1,-9]
expected[2,[2,3]] = [1,-7]
expected[3,[2,3]] = [1,-7]
expected[4,[1,3]] = [1,1]
expected[5,[4,5,6]] = [1,1,-6]
expected[6,[4,5,6]] = [1,1,-6]
expected[7,[6,7,8]] = [1,1,-6]
expected[8,[6,7,8]] = [1,1,-6]
expected[9,8] = 1
expected[10,[9,10,11]] = [1,1,-5]
expected[11,[9,10,11]] = [1,1,-5]
assert np.array_equal(A, expected)
assert np.array_equal(bias, [1,-6,1,-4,-1,0,-5,0,-5,0,0,-4])
assert np.array_equal(initial, [4,0,3,0,0,0,0,0,0,0,1,0])
expected_readout = np.zeros((4,12))
expected_readout[np.arange(4),[4,6,9,11]] = [4,4,3,3]
assert np.array_equal(readout, expected_readout)

# Clock lemma:
# q+ = relu(q+1-P*p), p+ = relu(q+3-P-P*p)
# cycles through integer q in [0,P-1], with p=1 exactly at q=P-1.
Pa, Pb = int(-A[0,1]), int(-A[2,3])
phase_a = Pa - 1 - int(initial[0])
phase_b = Pb - 1 - int(initial[2])
coincidence, common_period = map(int, crt([Pa,Pb], [phase_a,phase_b]))

# Divider lemma for isolated, period-L inputs:
# q+ = relu(q+u-M*p), p+ = relu(q+u-M*p-(M-1)).
# Starting at q=a,p=0, the output period is M*L, and its phase is
# input_phase + (M-a-1)*L + 1. The source also delays p2 by one step.
periods = [common_period]
phases = [coincidence + 1]
for qidx, pidx, extra_delay in [(5,6,0),(7,8,1),(10,11,0)]:
    M = int(-A[qidx,pidx])
    a = int(initial[qidx])
    L, f = periods[-1], phases[-1]
    periods.append(M*L)
    phases.append(f + (M-a-1)*L + 1 + extra_delay)

assert all(0 < f < P for P,f in zip(periods, phases))
target_W = np.zeros((8,8), dtype=np.float64)
target_b = np.zeros(8, dtype=np.float64)
target_V = np.zeros((4,8), dtype=np.float64)
target_h0 = np.zeros(8, dtype=np.float64)
for j,(P,f,amplitude) in enumerate(zip(periods, phases, [4,4,3,3])):
    q,p = 2*j,2*j+1
    target_W[q:q+2,q:q+2] = [[1,-P],[1,-P]]
    target_b[q:q+2] = [1,3-P]
    target_h0[q] = P-1-f
    target_V[j,p] = amplitude

np.savez("/work/answer.npz", W=target_W, b=target_b, V=target_V,
         c=s["c"].copy(), h0=target_h0)
np.save("/work/source_start.npy", s["h0"][None,:])
target_start = np.zeros((1,21), dtype=np.float64)
target_start[0,:8] = target_h0
np.save("/work/target_start.npy", target_start)

print("Exact normalized weight identities: verified")
print("Periods:", periods)
print("Phases:", phases)
print("Target h0:", target_h0)
print("Target W:\n", target_W)
print("Target b:", target_b)
print("Target V:\n", target_V)
print("Target c:", s["c"])
