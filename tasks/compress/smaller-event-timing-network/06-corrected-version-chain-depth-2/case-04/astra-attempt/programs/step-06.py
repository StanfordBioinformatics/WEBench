# WHY: Compare only EXECUTE-returned outputs and certify the counter
# decomposition through static, exact transformations of the weights.
import numpy as np

r1 = np.load("/work/pass_1.npz")
r2 = np.load("/work/pass_2.npz")
ys = r1["source__outputs"]
yt = r2["answer__outputs"]
print("Maximum absolute errors by starting state:",
      np.max(np.abs(ys-yt), axis=(1,2)))
print("Bit-exact equality:", np.array_equal(ys, yt))
for sample in range(2):
    print("Measured event indices, sample", sample)
    for j, baseline in enumerate([-2, 0, -2, 0]):
        event_indices = np.flatnonzero(ys[sample,:,j] != baseline)
        print(" output", j, ":", event_indices.tolist())

# Exact positive-diagonal change of coordinates on all output ancestors.
idx = [14, 1, 15, 11, 3, 5, 7, 8, 10, 4, 6]
scales = np.array([1/32, 1/2, 1/16, 1/8, 1/4, 1/8,
                   1, 2, 1/8, 1, 16], dtype=np.float64)
outside = sorted(set(range(16))-set(idx))
assert np.count_nonzero(W["W"][np.ix_(idx, outside)]) == 0
N = scales[:,None] * W["W"][np.ix_(idx,idx)] / scales[None,:]
nb = scales * W["b"][idx]
NV = W["V"][:,idx] / scales[None,:]
assert np.count_nonzero(W["V"][:,outside]) == 0

expected = np.zeros((11,11))
expected[0, [0,1]] = [1,-11]
expected[1, [0,1]] = [1,-11]
expected[2, [2,3]] = [1,-9]
expected[3, [2,3]] = [1,-9]
expected[4, [2,3]] = [-1,9]
expected[5, [1,4]] = [1,1]
expected[6, [5,6,7]] = [1,1,-5]
expected[7, [5,6,7]] = [1,1,-5]
expected[8, [7,8,9]] = [1,1,-6]
expected[9, [7,8,9]] = [1,1,-6]
expected[10, 9] = 1
expected_b = np.array([1,-8,1,-6,0,-1,0,-4,0,-5,0])
expected_V = np.zeros((4,11))
expected_V[0,10] = 1
expected_V[1,5] = 4
expected_V[2,9] = 2
expected_V[3,7] = 1
assert np.array_equal(N, expected)
assert np.array_equal(nb, expected_b)
assert np.array_equal(NV, expected_V)
assert np.array_equal(W["c"], [-2,0,-2,0])
print("All normalized weight identities hold exactly.")

proof = """Exact algebraic design certificate
Let R be ReLU. A clock of period P has
  x'=R(x-P*a+1), a'=R(x-P*a+3-P).
Its invariant integer states have 0<=x<=P-1 and
a=1 iff x=P-1. Splitting into x<=P-3, x=P-2, and
x=P-1 shows that x advances modulo P and a marks wrap.
Thus a clock seeded with x=P-1-f, a=0, 0<f<P,
has event congruence t=f mod P.

The exact normalized source weight identities verified above give:
  clock A: P=11, x0=5;
  clock B: P=9, x0=4;
  rB'=R(9*aB-xB), u'=R(aA+rB-1).
On B's invariant states R(9*aB-xB)=aB, so rB is its delay.
Binary coincidence and CRT yield u's period 99, phase 6.

A divide-by-K stage is
  x'=R(x-K*a+u), a'=R(x-K*a+u-(K-1)).
For binary u, the integer invariant has 0<=x<=K and
a=1 iff x=K. The update subtracts K once upon firing.
For isolated input events of period P and phase f, and initial
a=0, 0<=x0<K, output events have period K*P and phase
f+1+(K-x0-1)*P, provided the initial phase is taken before
the first nonnegative input event. This follows by event counting,
not by trajectory evaluation.

Source D has K=5, x0=2 and is driven by u.
Source E has K=6, x0=2 and is driven by D.
The four outputs are a one-step delay of E minus 2,
4*u, 2*E-2, and D.
Their periods are [2970,99,2970,495] and phases
[1692,6,1691,205]. All relevant delayed initial coordinates
are zero, consistent with these positive phases.
The submitted independent clocks use exactly these parameters.

The invariant bounds keep every target state and arithmetic
operation in a small integer range, hence exact in float64.
The argument applies for all nonnegative steps, including 0..300000.
Empirical checks: EXECUTE passes 1 and 2 only, 1024 updates for
the supplied initial state and one predeclared diagnostic seed.
"""
with open("/work/certificate.txt", "w") as f:
    f.write(proof)
