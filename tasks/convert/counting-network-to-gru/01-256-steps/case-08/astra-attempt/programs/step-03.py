# WHY: Undo the source's power-of-two rescaling and inspect algebraic equations,
# without evaluating either network on inputs.
import numpy as np
s=np.load("/work/source.npz")
d=np.array([1/16,4,1/8,8,8,2,1/4,1/8,1,1/8,1,1/4,2,8,1/16,
            2,1,1/8,8,1,16,4,1/2,1/4,1/8,16,2,1/8,8,1/8,
            1/8,1/8,4,1/4,16,1,1/16,2,8,1/16],dtype=np.float64)
A=s["W"]*d[None,:]/d[:,None]
U=s["U"]/d[:,None]
b=s["b"]/d
V=s["V"]*d[None,:]
np.savez("/work/normalized.npz",W=A,U=U,b=b,V=V,c=s["c"],d=d)
for i in range(40):
    print(i,"b",b[i],"U",U[i].tolist(),"W",
          [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])])
print("Normalized output coefficients:")
for j in range(4):
    print(j,"constant",s["c"][j],
          [(int(i),float(V[j,i])) for i in np.flatnonzero(V[j])])
eps=2.0**-12
counter_bound=256*24**3*eps**2/3
print("Counter error bound in integer-count units:",counter_bound)
print("Minimum positive carry-gate logit:",128*(0.5-counter_bound))
print("Analogue output error bound:",17*(2.0**-16)**2/3)
