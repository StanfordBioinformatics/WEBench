# WHY: Normalize the supplied weights algebraically to expose clock/counter equations.
# No recurrent update or network evaluation is performed.
import numpy as np
from fractions import Fraction

names = ["a","pa","qa","b","pb","qb","c","pc","qc",
         "d","pd","qd","e","pe","g0","g2","u","f","pf"]
idx = np.array([7,1,8,13,3,5,17,9,4,11,16,15,10,6,0,14,12,2,18])
s = np.array([1,1/16,32,1/2,1/32,1,1/8,2,1/4,
              1/4,2,2,16,1/8,1/8,8,32,8,8], dtype=np.float64)
A = s[:,None] * W["W"][np.ix_(idx,idx)] / s[None,:]
B = s * W["b"][idx]
H = s * W["h0"][idx]
C = W["V"][:,idx] / s[None,:]

def fmt(x):
    return str(Fraction(float(x)))

for i, name in enumerate(names):
    terms = [f"({fmt(A[i,j])})*{names[j]}" for j in range(19) if A[i,j] != 0]
    if B[i] != 0:
        terms.append(fmt(B[i]))
    print(f"{name}' = relu(" + " + ".join(terms) + ")")
print("Normalized initial coordinates:", dict(zip(names, H.tolist())))
for i in range(4):
    terms = [f"({fmt(C[i,j])})*{names[j]}" for j in range(19) if C[i,j] != 0]
    terms.append(fmt(W["c"][i]))
    print(f"y{i} = " + " + ".join(terms))

np.savez("/work/normalized_weights.npz", A=A, B=B, H=H, C=C, names=np.array(names))
