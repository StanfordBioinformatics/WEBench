# WHY: Certify algebraic counter identities from the stored arrays, without stepping the network.
import sympy as sp
import numpy as np

def Q(x):
    return sp.Rational(float(x))

A = W["W"]
b = W["b"]
h0 = W["h0"]
specs = [
    ("A", 5, 3, 21),
    ("B", 12, 4, 1),
    ("C", 6, 14, 9),
    ("D", 10, 11, 15),
    ("E", 18, 16, 22),
    ("F", 20, 8, 7),
]
records = []
for name, x, f, p in specs:
    sx = Q(b[x])
    sf = Q(A[f,x]) * sx
    N = -Q(A[f,f])
    spulse = -Q(A[p,x]) * sx

    assert N.is_Integer and N > 3
    assert sx > 0 and sf > 0 and spulse > 0
    assert set(np.flatnonzero(A[x])) == {x, f}
    assert set(np.flatnonzero(A[f])) == {x, f}
    assert set(np.flatnonzero(A[p])) == {x, f}
    assert Q(A[x,x]) == 1
    assert Q(A[x,f]) * sf / sx == -N
    assert Q(A[f,x]) * sx / sf == 1
    assert Q(b[f]) / sf == -(N-3)
    assert Q(A[p,f]) * sf / spulse == N
    assert Q(b[p]) == 0

    q0 = Q(h0[x]) / sx
    assert q0.is_Integer and 0 < q0 < N-1
    assert Q(h0[f]) == 0 and Q(h0[p]) == 0

    r = int((N-1-q0) % N)
    record = dict(name=name, x=x, f=f, p=p, sx=str(sx),
                  sf=str(sf), spulse=str(spulse), N=int(N),
                  q0=int(q0), end_event_residue=r)
    records.append(record)
    print(record)
    print("  length factorization:", sp.factorint(N))

print("Verified canonical identities:")
print("  q' = relu(q + 1 - N*f)")
print("  f' = relu(q - (N-3) - N*f)")
print("  p' = relu(N*f - q)")
print("Here each variable is divided by its certified positive scale.")
print("Invariant cycle: integer q in [0,N-1], f = 1 exactly when q=N-1.")
print("On that cycle q advances modulo N, and p is the one-step-delayed end event.")

import json
with open("/work/counter_certificate.json", "w") as out:
    json.dump(records, out, indent=2)
