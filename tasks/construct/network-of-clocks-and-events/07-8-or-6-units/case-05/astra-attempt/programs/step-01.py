# WHY: Derive event periods algebraically and write four exact two-unit clocks;
# no network is executed and no weights are fitted to examples.
import os
import numpy as np
from sympy.ntheory.modular import crt

os.makedirs("/work", exist_ok=True)

def gate_train(first, period, initial_count, modulus):
    # At input event k (zero-based), the updated count is initial_count+k+1.
    k = (-initial_count - 1) % modulus
    return first + k * period + 1, period * modulus

def intersect_then_delay(first, period, residue, modulus):
    # Solve first+k*period == residue (mod modulus), then delay one step.
    k = ((residue - first) * pow(period, -1, modulus)) % modulus
    return first + k * period + 1, period * modulus

max_time, counter_period = map(int, crt([7, 11], [1, 9]))
zero_time, _ = map(int, crt([7, 11], [2, 10]))

A = (max_time + 1, counter_period)
D = (zero_time + 1, counter_period)
G4 = gate_train(*A, initial_count=4, modulus=7)
B = intersect_then_delay(*G4, residue=9, modulus=12)
E = intersect_then_delay(*G4, residue=8, modulus=12)
G5 = gate_train(*B, initial_count=2, modulus=5)
G6 = gate_train(*G5, initial_count=2, modulus=5)

trains = [D, E, G5, G6]
assert trains == [(66, 77), (4533, 6468),
                  (16931, 32340), (81612, 161700)]

W = np.zeros((8, 8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4, 8), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)

for j, ((first, period), scale) in enumerate(zip(trains, [2, 4, 1, 4])):
    assert 0 < first < period
    q, p = 2*j, 2*j+1
    W[q, q], W[q, p] = 1, -period
    W[p, q], W[p, p] = 1, -period
    b[q], b[p] = 1, 3-period
    h0[q] = period-1-first
    V[j, p] = scale

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 for a in tensors.values())
assert all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e12
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)

print("Algebraic event trains (first, period):")
for name, train in zip(["A", "G4", "B", "D", "E", "G5", "G6"],
                       [A, G4, B, D, E, G5, G6]):
    print(name, train)
print("h0:", h0.tolist())
print("Largest tensor magnitude:", max(np.max(np.abs(a)) for a in tensors.values()))
print("Saved /work/answer.npz")
