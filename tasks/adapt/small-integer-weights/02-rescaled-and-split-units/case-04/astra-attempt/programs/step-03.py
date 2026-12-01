# WHY: Collapse positive duplicate second-layer rays and expose the remaining integer-gauge constraints at the output layer.
import numpy as np
from fractions import Fraction
np.set_printoptions(precision=14, suppress=True, linewidth=200)
S=np.load("/work/source_weights.npz")
R=np.load("/work/reduced_first.npz")
V2=R["V2"]
rays=[]; groups=[]; scales=[]
for v in V2:
    vmax=np.max(np.abs(v))
    for k in range(1,128):
        trial=v/vmax*k
        p=np.rint(trial).astype(int)
        if np.max(np.abs(trial-p))<1e-9:
            scale=np.dot(v,p)/np.dot(p,p)
            break
    else:
        raise ValueError("No integer ray")
    g=next((j for j,q in enumerate(rays) if np.array_equal(p,q)),None)
    if g is None:
        g=len(rays); rays.append(p)
    groups.append(g); scales.append(scale)
Q=np.array(rays)
U=np.zeros((10,len(Q)))
U[np.arange(10),groups]=scales
C=(S["W3"]/S["out_scale"][:,None])@U
c=S["b3"]/S["out_scale"]
print("Primitive second-layer augmented rows:\n",Q)
print("Source second-layer group assignments:",groups)
print("Source second-layer scales:",scales)
print("Second-layer weight reconstruction error:",np.max(np.abs(V2-U@Q)))
print("Output coefficient matrix:\n",C)
print("Output coefficients as small rationals:")
for row in C:
    print([str(Fraction(float(x)).limit_denominator(10000)) for x in row])
print("Output bias:",c)
np.savez("/work/collapsed.npz",P=R["P"],T=R["T"],Q=Q,U=U,C=C,c=c)
