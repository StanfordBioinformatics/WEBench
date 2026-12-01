# WHY: Bound reconstruction and floating-point errors over the full input cube, without evaluating any input.
import numpy as np
from fractions import Fraction as F

s = np.load("/work/source_weights.npz")
r = np.load("/work/reduced_stage1.npz")
m = np.load("/work/reduction_metadata.npz")
a = np.load("/work/answer.npz")
m1 = np.array([0,1,2,3,4,1,5,6,2,3,7])
m2 = m["mapping2"]
s1 = [F(float(t)) for t in r["scales1"]]
s2 = [F(float(t)) for t in m["scales2"]]
def fractions(arr):
    return np.array([F(float(t)) for t in arr.flat], dtype=object).reshape(arr.shape)
W1, b1, W2, b2, W3, b3, os = [
    fractions(s[k]) for k in ("W1","b1","W2","b2","W3","b3","out_scale")
]
A1, a1, A2, a2, A3, a3 = [
    fractions(a[k]) for k in ("A1","a1","A2","a2","A3","a3")
]
U1 = [max(F(0), a1[j] + 4*sum(abs(t) for t in A1[j])) for j in range(8)]
E1 = [
    4*sum(abs(W1[i,k]-s1[i]*A1[m1[i],k]) for k in range(7))
    + abs(b1[i]-s1[i]*a1[m1[i]]) for i in range(11)
]
C2 = [[sum(W2[i,k]*s1[k] for k in range(11) if m1[k] == j)
       for j in range(8)] for i in range(8)]
E2 = [
    sum(abs(W2[i,k])*E1[k] for k in range(11))
    + sum(abs(C2[i][j]-s2[i]*A2[m2[i],j])*U1[j] for j in range(8))
    + abs(b2[i]-s2[i]*a2[m2[i]]) for i in range(8)
]
U2 = [max(F(0), a2[i]+sum(max(F(0),A2[i,j])*U1[j] for j in range(8)))
      for i in range(5)]
C3 = [[sum(W3[i,k]*s2[k] for k in range(8) if m2[k] == j)
       for j in range(5)] for i in range(3)]
E3 = [
    sum(abs(W3[i,k])*E2[k] for k in range(8))
    + sum(abs(C3[i][j]-os[i]*A3[i,j])*U2[j] for j in range(5))
    + abs(b3[i]-os[i]*a3[i]) for i in range(3)
]

# A gamma_32 bound using epsilon (twice unit roundoff) covers every affine dot product.
eps = F(1, 2**52)
gamma = 32*eps/(1-32*eps)
M1 = [4*sum(abs(t) for t in W1[i])+abs(b1[i]) for i in range(11)]
R1 = [gamma*t for t in M1]
M2 = [sum(abs(W2[i,k])*(M1[k]+R1[k]) for k in range(11))+abs(b2[i])
      for i in range(8)]
R2 = [sum(abs(W2[i,k])*R1[k] for k in range(11))+gamma*M2[i]
      for i in range(8)]
M3 = [sum(abs(W3[i,k])*M2[k]*(1+gamma) for k in range(8))+abs(b3[i])
      for i in range(3)]
R3 = [sum(abs(W3[i,k])*R2[k] for k in range(8))+gamma*M3[i]
      for i in range(3)]
Rout = [eps*abs(os[i])*(sum(abs(A3[i,j])*U2[j] for j in range(5))+abs(a3[i]))
        for i in range(3)]
total = [E3[i]+R3[i]+Rout[i] for i in range(3)]
print("Exact-weight reconstruction error bounds:", [float(t) for t in E3])
print("Source float64 rounding bounds:", [float(t) for t in R3])
print("Total bounds including output scaling:", [float(t) for t in total])
assert all(t < F(1, 10**6) for t in total)
print("All three bounds are below the 1e-6 gate throughout [-4,4]^7.")
np.savez("/work/error_bounds.npz", reconstruction=np.array(E3,dtype=float),
         total=np.array(total,dtype=float))
