# WHY: Compile the automaton algebraically and certify decoding margins over the entire Boolean cube without evaluating a network.
import numpy as np
from fractions import Fraction as F

p = np.load("/work/program_arrays.npz")
E, o = p["encoding"], p["offset"]
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

state = np.arange(28, 38)
gate0 = np.arange(38, 48)
gate1 = np.arange(48, 58)

# Initial delay chain: ReLU(2*x_i-1), ReLU(1-2*x_i), in coordinate order.
A = 2.0 * np.linalg.solve(E, np.eye(14, dtype=np.float64))
rail_bias = -1.0 - o @ A
U[:, 0:28:2] = A
U[:, 1:28:2] = -A
c[0:28:2] = rail_bias
c[1:28:2] = -rail_bias
c[state] = initial

# Shift one rail per recurrent step; the last delay cell receives zero.
R[np.arange(1, 28), np.arange(27)] = 1.0

# Gate each state using the two leading rails.
R[np.ix_(state, gate0)] = np.eye(10)
R[np.ix_(state, gate1)] = np.eye(10)
R[0, gate0] = -2.0
R[1, gate1] = -2.0

# Merge the selected transition branch into the state register.
R[np.ix_(gate0, state)] = T0
R[np.ix_(gate1, state)] = T1
V[state, 0] = accept

# Exact rational residual analysis of the stored float64 decoder.
EF = [[F.from_float(float(v)) for v in row] for row in E]
AF = [[F.from_float(float(v)) for v in row] for row in A]
of = [F.from_float(float(v)) for v in o]
cf = [F.from_float(float(v)) for v in rail_bias]
q_bound = [
    sum((abs(EF[i][j]) for i in range(14)), F(0)) + abs(of[j])
    for j in range(14)
]

# Conservative roundoff allowance for each length-14 affine evaluation.
u = F(1, 2**53)
gamma = 32*u / (1 - 32*u)
tiny = F(1, 2**1074)
q_error = [gamma*z + 64*tiny for z in q_bound]
residual_bounds, total_bounds = [], []

for k in range(14):
    residual = abs(sum((of[j]*AF[j][k] for j in range(14)), F(0))
                   + cf[k] + 1)
    for i in range(14):
        entry = sum((EF[i][j]*AF[j][k] for j in range(14)), F(0))
        residual += abs(entry - (2 if i == k else 0))
    propagated = sum((q_error[j]*abs(AF[j][k]) for j in range(14)), F(0))
    decoder_roundoff = gamma * (
        sum(((q_bound[j] + q_error[j])*abs(AF[j][k])
             for j in range(14)), F(0)) + abs(cf[k])
    ) + 64*tiny
    residual_bounds.append(residual)
    total_bounds.append(residual + propagated + decoder_roundoff)

error_bound = max(total_bounds)
assert error_bound < F(1, 4)
assert np.array_equal(U[:, 1:28:2], -U[:, 0:28:2])
assert np.array_equal(c[1:28:2], -c[0:28:2])

weights = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in weights.values())
assert sum(a.size for a in weights.values()) == 4351
np.savez("/work/answer.npz", **weights)

proof = """All-domain invariant:
Each bit has one rail exactly zero and the other greater than 3/4.
At even time 2k, the state register is the one-hot automaton state after k bits,
and both gate blocks are zero. The leading rails describe bit k+1.
At the next step, exactly the selected gate block copies that state; the other
gate block and the state block are zero. At the following step, transition
rows merge the selected gate into the next one-hot state. Both gates become
zero because the previous state was zero and both rail blockers are nonnegative.
The delay chain advances two cells during these two steps.
Thus time 28 holds the state after all 14 bits, and V reads its accept value.
Rail copies and surviving 0/1 state arithmetic are exact in binary64.
"""
with open("/work/construction_certificate.txt", "w") as f:
    f.write(proof)
    f.write("\nExact decoder residual bound: " + str(float(max(residual_bounds))))
    f.write("\nConservative binary64 decoder error bound: " + str(float(error_bound)))

print("Saved /work/answer.npz; parameters:", sum(a.size for a in weights.values()))
print("Exact decoder residual bound:", float(max(residual_bounds)))
print("Conservative binary64 decoder error bound:", float(error_bound))
print("Certified active-rail lower bound:", float(1 - error_bound))
print("Certified wrong-branch rejection margin:", float(1 - 2*error_bound))
print("No network forward evaluations were performed.")
