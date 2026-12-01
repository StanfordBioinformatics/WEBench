# WHY: Verify the canonical weight structure, then derive periods by integer
# congruence arithmetic—not by evaluating recurrent states—and write the answer.
import numpy as np
from math import gcd, lcm
import json

z = np.load("/work/normalized_weights.npz")
A, B, H, C = (z[k] for k in ("A", "B", "H", "C"))
bases = (0, 3, 6, 9)
N = tuple(int(-A[i+1, i+1]) for i in bases)
M = int(-A[13, 13])
K = int(-A[18, 18])

# Verify every normalized weight against the clock/counter/gate mechanism.
AA = np.zeros_like(A)
BB = np.zeros_like(B)
for i, n in zip(bases, N):
    AA[i, i], AA[i, i+1], BB[i] = 1, -n, 1
    AA[i+1, i], AA[i+1, i+1], BB[i+1] = 1, -n, 3-n
    AA[i+2, i], AA[i+2, i+1] = -1, n
    x0 = int(H[i])
    assert H[i] == x0 and 0 <= x0 < n
    assert H[i+1] == int(x0 == n-1)
    assert H[i+2] == int(x0 == 0)

for x, p, inp, modulus in ((12,13,7,M), (17,18,16,K)):
    for row in (x,p):
        AA[row,x], AA[row,p], AA[row,inp] = 1, -modulus, 1
    BB[p] = 1-modulus
    assert H[x] == int(H[x]) and 0 <= H[x] < modulus and H[p] == 0

for row, j, k in ((14,4,8), (15,1,13), (16,5,10)):
    AA[row,j] = AA[row,k] = 1
    BB[row] = -1

CC = np.zeros_like(C)
CC[0,14], CC[1,13], CC[2,15], CC[3,18] = 4, 3, 4, 1
assert np.array_equal(A, AA)
assert np.array_equal(B, BB)
assert np.array_equal(C, CC)
assert np.array_equal(W["c"], np.array([0,3,-3,-3], dtype=float))

# Congruence offsets follow analytically from the invariant clock cycles.
rp = tuple((n-1-int(H[i])) % n for i,n in zip(bases,N))
rq = tuple((-int(H[i])) % n for i,n in zip(bases,N))

compatible0 = (rp[1]-rq[2]) % gcd(N[1],N[2]) == 0
P0 = lcm(N[1],N[2]) if compatible0 else 1

P1 = N[2] * M
rpe = (rp[2] + 1 + (M-int(H[12])-1)*N[2]) % P1

compatible2 = (rp[0]-rpe) % gcd(N[0],P1) == 0
P2 = lcm(N[0],P1) if compatible2 else 1

compatible3 = (rq[1]-rp[3]) % gcd(N[1],N[3]) == 0
input_period3 = lcm(N[1],N[3])
P3 = input_period3*K if compatible3 else 1

periods = [P0,P1,P2,P3]
print("Clock moduli:", N)
print("Counter moduli:", M,K)
print("Last-position offsets:", rp)
print("First-position offsets:", rq)
print("First counter pulse offset:", rpe)
print("Coincidence compatibility (outputs 0,2; counter-3 input):",
      compatible0, compatible2, compatible3)
print("Relevant gcds:", gcd(N[1],N[2]), gcd(N[0],P1), gcd(N[1],N[3]))
print("Second counter input period:", input_period3)
print("Exact periods:", periods)

digit_strings = [str(p).zfill(24) for p in periods]
assert all(len(s) == 24 for s in digit_strings)
period_digits = np.array([[int(ch) for ch in s] for s in digit_strings],
                         dtype=np.float64)
np.savez("/work/answer.npz", period_digits=period_digits)
print("Digit rows:", digit_strings)

with open("/work/period_derivation.json", "w") as f:
    json.dump({"clock_moduli":N, "counter_moduli":[M,K],
               "periods":periods, "method":"weight normalization and exact congruence arithmetic"},
              f, indent=2)
