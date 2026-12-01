# WHY: Verify an exact coordinate normalization and derive compressed clocks
# from modular-clock and event-counter identities, without executing a network.
import numpy as np
from sympy.ntheory.modular import crt

src = np.load("/work/source_arrays.npz")
scale = np.array([
    2, .25, 16, 1, .5, .125, .25, 1/32, 8, .5,
    2, 1, .25, .125, 1, .125, 1, 8, 8, .125,
    2, 1, 16, 1/16, 1/32
], dtype=np.float64)
A = src["W"] * scale[None, :] / scale[:, None]
B = src["b"] / scale
Z0 = src["h0"] / scale
C = src["V"] * scale[None, :]

# Complete normalized equations, including disconnected units.
rows = [
    {0:-7, 1:1}, {0:-7, 1:1}, {2:-6, 5:1},
    {3:1, 10:1, 14:-6}, {4:1, 19:-6, 20:1},
    {2:-6, 5:1}, {6:-8, 16:1}, {6:8, 16:-1},
    {15:8, 17:-1}, {9:1, 14:1, 21:-5}, {19:1},
    {6:1, 21:1}, {2:6, 5:-1}, {11:1, 13:-6, 23:1},
    {3:1, 10:1, 14:-6}, {15:-8, 17:1}, {6:-8, 16:1},
    {15:-8, 17:1}, {10:1}, {4:1, 19:-6, 20:1},
    {2:1, 24:1}, {9:1, 14:1, 21:-5}, {21:1},
    {11:1, 13:-6, 23:1}, {0:7, 1:-1}
]
expected_A = np.zeros_like(A)
for i, row in enumerate(rows):
    for j, value in row.items():
        expected_A[i,j] = value
expected_B = np.array([
    -4,1,-3,0,0,1,-5,0,0,0,0,-1,0,-5,-5,-5,1,1,0,-5,-1,-4,0,0,0
], dtype=np.float64)
expected_Z0 = np.zeros(25)
for i, value in {1:2, 3:1, 4:2, 5:2, 16:3, 17:3, 23:1}.items():
    expected_Z0[i] = value
expected_C = np.zeros((4,25))
expected_C[0,22] = 3
expected_C[1,11] = 3
expected_C[2,13] = 2
expected_C[3,10] = 3
assert np.array_equal(A, expected_A)
assert np.array_equal(B, expected_B)
assert np.array_equal(Z0, expected_Z0)
assert np.array_equal(C, expected_C)
assert np.array_equal(src["c"], [0,1,-3,2])
print("All normalized weight, bias, readout, and initial-coordinate identities verified.")

# Clock identity:
# x' = relu(x+1-P*q), q' = relu(x-P*q-(P-3)).
# On x in {0,...,P-1}, q=1 iff x=P-1, this is a modulo-P clock.
def clock_parameters(x_index, q_index):
    period = int(-A[x_index, q_index])
    phase = period - 1 - int(Z0[x_index])
    assert A[q_index, x_index] == 1
    assert A[q_index, q_index] == -period
    assert B[q_index] == -(period - 3)
    assert Z0[q_index] == 0
    return period, phase

p7, phi7 = clock_parameters(1, 0)
p6, phi6 = clock_parameters(5, 2)
p8, phi8 = clock_parameters(16, 6)

# relu(P*q-x)=q on the clock invariant, so unit 24 is a one-step delay.
joint_residue, joint_period = crt([p7,p6], [(phi7+1) % p7, phi6])
base = (int(joint_period), int(joint_residue)+1)

# Counter identity:
# a' = relu(a+u-m*p), p' = relu(a+u-m*p-(m-1)).
# r=a-m*p obeys r'=(r+u) mod m, with p' the wrap indicator.
# For a periodic unit pulse, derive its divided period and first-event phase.
def divide_event(parameters, count_index, pulse_index):
    period, phase = parameters
    modulus = int(-A[count_index, pulse_index])
    initial_residue = int(Z0[count_index])
    assert Z0[pulse_index] == 0
    assert 0 <= initial_residue < modulus
    assert B[pulse_index] == -(modulus-1)
    return modulus*period, phase+(modulus-initial_residue-1)*period+1

counter1 = divide_event(base, 4, 19)
output3 = (counter1[0], counter1[1]+1)
counter2 = divide_event(output3, 3, 14)
counter3 = divide_event(counter2, 9, 21)

# The AND in unit 11 passes every counter-3 event:
assert counter3[0] % p8 == 0
assert counter3[1] % p8 == phi8
output01 = (counter3[0], counter3[1]+1)
output2 = divide_event(output01, 23, 13)

parameters = [output01, output2, output3]
print("Derived (period, first-event phase):", parameters)
assert parameters == [(7560,7221), (45360,37462), (252,162)]

TW = np.zeros((6,6), dtype=np.float64)
Tb = np.zeros(6, dtype=np.float64)
TV = np.zeros((4,6), dtype=np.float64)
Th0 = np.zeros(6, dtype=np.float64)
for k, (period, phase) in enumerate(parameters):
    x, q = 2*k, 2*k+1
    assert 0 < phase < period
    TW[x,x], TW[x,q], Tb[x] = 1, -period, 1
    TW[q,x], TW[q,q], Tb[q] = 1, -period, -(period-3)
    Th0[x] = period-1-phase
TV[0,1] = TV[1,1] = 3
TV[2,3] = 2
TV[3,5] = 3
np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=src["c"].copy(), h0=Th0)

np.save("/work/source_initial.npy", src["h0"][None,:])
target_input = np.zeros((1,25), dtype=np.float64)
target_input[0,:6] = Th0
np.save("/work/target_initial.npy", target_input)
print("Target h0:", Th0)
print("Largest submitted magnitude:",
      max(np.max(np.abs(a)) for a in (TW,Tb,TV,src["c"],Th0)))
